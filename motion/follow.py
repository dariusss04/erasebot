"""The 1 kHz loop that follows a board path. Shared by the simulator (SimArm) and the real FR3 (FrankaArm).

An arm has:
  state()                 dict q, dq, J, pos, R, coriolis, and optionally ticks (ms since the last read)
  step(tau, last)         write the torques; last=True ends the control (real robot: motion_finished)
  contact_force(normal)   normal force between tool and board, N
  start()                 optional: begin torque control. Before it, state() is a plain read (no deadline).
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import controller, trajectory


def _turn(R0, R1, dt, speed):
    """Rotations from R0 to R1, min-jerk timed, at most `speed` rad/s on average, at least 1 s."""
    angle = np.linalg.norm(controller.orientation_error(R1, R0))
    n = int(max(1.0, angle / speed) / dt)
    u = np.linspace(0, 1, n)
    s = 10 * u**3 - 15 * u**4 + 6 * u**5
    return Slerp([0, 1], Rotation.from_matrix([R0, R1]))(s).as_matrix()


SETTLE_TICKS = 300       # hold the last target 0.3 s, so the session ends with the arm at rest
FORCE_KI = 0.002        # m per N per s: 5 N short of the target pushes the target 10 mm/s deeper
FORCE_BACK = 3.0        # too much force: pull back this many times faster. Static friction lets go in jumps (FR3,
                        # 2026-11-30: -1.8 to -3.3 N in steps, robot still); a fast pull-back keeps a jump a short bump
FORCE_FILTER = 0.01     # per tick: ~100 ms low-pass on the force estimate, which is noisy tick to tick
TOUCH = 0.7             # share of the target force that counts as "touching" when a stroke starts
TOUCH_WAIT = 5.0        # s: start the stroke anyway after this long (no board found, or a bad estimate)
FRICTION_SHARE = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5])   # friction help per joint: the wrist joints are smaller
FRICTION_SPEED = 0.02   # rad/s: the help fades in over this planned joint speed, so starts and stops stay smooth


def run(arm, polylines, T_board, motion=trajectory.Motion(), k_normal=600.0, q_rest=None, on_tick=None,
        turn_speed=0.5, k_plane=1000.0, k_rot=30.0, force_target=None, max_force=20.0, friction_nm=0.0,
        k_null=10.0, approach=True):
    """Follow polylines (board frame, m) on the board at T_board (base frame, z out of the board).
    First turns the tool onto the board normal on the spot, then follows the path.
    force_target (N): force loop on. The force estimate is tared in the air before each press; each stroke waits
    at its start until the tool really presses, and while in contact the target moves deeper (or back) until the
    estimate reads force_target. It corrects a board that is off by a few mm and joint friction. The extra depth
    is capped so the spring never asks for more than max_force. Each stroke starts from no extra depth.
    friction_nm: up to this much torque per joint in the direction the plan moves it (joint friction compensation).
    k_null: posture spring per joint (Nm/rad, number or 7 values), pulling the elbow to q_rest without moving the tool.
    approach=False: start from where the tool is, keep its present angle (no turn onto the board) and hold the present
    posture. For a pose chosen by hand above the board (the erase pose) that is natural for the arm.
    on_tick(i, n, pos, force) runs every tick; return True from it to lift the tool and stop.
    Returns a log dict of arrays."""
    s = arm.state()
    if approach:
        R0, R_d = s["R"], trajectory.tool_rotation(T_board, s["R"])
        turn = _turn(R0, R_d, motion.dt, turn_speed)
        # Out over the board first, keeping the tool's angle: a straight move to stage_m above the path's start.
        # The turn onto the board happens there, with the arm stretched out, not folded up near the base.
        p0 = np.asarray(polylines[0][0], float)
        stage_b = np.array([p0[0], p0[1], max(motion.stage_m, motion.hover_m)])
        stage = trajectory.to_base(T_board, stage_b[None])[0]
        out = trajectory._line(s["pos"], stage, motion.v_free, motion.accel, motion.dt)
    else:                                             # from here, no detour: only lay the tool flat on the board
        # The recorded erase pose leaves the pad a few degrees off the board (6 deg in the FK check), so it would
        # wipe on its edge. Turn it flat on the spot, slowly; the spin about the normal stays as it is.
        R0, R_d = s["R"], trajectory.tool_rotation(T_board, s["R"])
        turn, stage = _turn(R0, R_d, motion.dt, turn_speed), s["pos"]
        stage_b = (np.linalg.inv(T_board) @ np.append(stage, 1))[:3]
        out = stage[None]
    head = len(out) + len(turn)
    marks = []
    t, pos_b, contact = trajectory.build(polylines, motion, start=stage_b, marks=marks)
    marks = [k + head for k in marks]
    pos_b = np.vstack([pos_b, np.repeat(pos_b[-1:], SETTLE_TICKS, axis=0)])   # hold the end: still before StopMove
    contact = np.concatenate([contact, np.zeros(SETTLE_TICKS, bool)])
    pos_d = np.vstack([out, np.repeat(stage[None], len(turn), axis=0), trajectory.to_base(T_board, pos_b)])
    contact = np.concatenate([np.zeros(head, bool), contact])
    vel_d = np.gradient(pos_d, motion.dt, axis=0)
    q_rest = s["q"] if q_rest is None else q_rest
    normal = T_board[:3, 2]
    K = controller.stiffness(T_board[:3, :3], k_plane=k_plane, k_normal=k_normal, k_rot=k_rot, free_spin=True)
    D = controller.damping(K, k_rot, T_board[:3, :3])

    controller.warm_up(s, K, D, friction_nm * FRICTION_SHARE)
    getattr(arm, "start", lambda: None)()
    n, i, tau, stopping = len(pos_d), 0, np.zeros(7), False
    loop = force_target is not None
    extra_max = max_force / k_normal - motion.depth_m             # deepest extra push the cap allows
    extra = w = f_off = 0.0                                       # extra depth (m), how much of it is applied
    f_filt, waiting, waited, was_contact, next_mark = None, False, 0, False, 0
    log = {k: [] for k in ("pos", "force", "err", "k", "extra")}
    while True:
        s = arm.state()
        k = min(i, n - 1)
        R_k = R0 if k < len(out) else turn[k - len(out)] if k < head else R_d
        engaged = loop and contact[k] and not stopping
        w += (float(engaged) - w) * FORCE_FILTER                  # fade the extra depth in and out, no jumps
        tau = controller.torque(s["q"], s["dq"], s["J"], s["pos"], s["R"], s["coriolis"],
                                pos_d[k] - normal * extra * w, R_k, K, D, q_rest, s.get("tau_d", tau),
                                v_d=np.zeros(3) if waiting else vel_d[k],
                                friction=friction_nm * FRICTION_SHARE, friction_speed=FRICTION_SPEED,
                                k_null=np.asarray(k_null, float))
        last = k == n - 1
        arm.step(tau, last)
        f_raw = arm.contact_force(normal)
        f_filt = f_raw if f_filt is None else f_filt + (f_raw - f_filt) * FORCE_FILTER
        if next_mark < len(marks) and k >= marks[next_mark]:      # in the air, just before pressing: tare
            f_off, next_mark = f_filt, next_mark + 1
        f = f_raw - f_off
        ticks = s.get("ticks", 1)
        if engaged:
            if not was_contact:                                   # a stroke starts: wait until it really presses,
                waiting, waited, extra = True, 0, 0.0             # from no extra depth (the last stroke's would slam)
            short = force_target - (f_filt - f_off)
            rate = FORCE_KI * (short if short > 0 else FORCE_BACK * short)
            extra = float(np.clip(extra + rate * ticks * motion.dt, -motion.depth_m, extra_max))
        if waiting:
            waited += ticks
            waiting = engaged and f_filt - f_off < TOUCH * force_target and waited * motion.dt < TOUCH_WAIT
        was_contact = bool(contact[k])
        log["pos"].append(s["pos"]); log["force"].append(f); log["k"].append(k); log["extra"].append(extra * w)
        e_rot = controller.orientation_error(R_k, s["R"])
        log["err"].append(np.linalg.norm(e_rot - (e_rot @ normal) * normal))    # tilt only: the spin is free
        if last:
            break
        if not stopping and on_tick and on_tick(k, n, s["pos"], f):
            stopping, waiting = True, False           # lift straight off the board from where the target is now
            lift = trajectory._line(pos_d[k], pos_d[k] + motion.hover_m * normal, motion.v_free / 2, motion.accel,
                                    motion.dt)
            pos_d = np.vstack([pos_d[:k + 1], lift])
            vel_d = np.vstack([vel_d[:k + 1], np.gradient(lift, motion.dt, axis=0)])
            contact = np.concatenate([contact[:k + 1], np.zeros(len(lift), bool)])
            n = len(pos_d)
        if not waiting:
            i += ticks                                # real robot: a missed tick moves the path on, not back

    log = {key: np.array(v) for key, v in log.items()}
    log.update(t=np.arange(len(log["k"])) * motion.dt, target=pos_d[log["k"]], contact=contact[log["k"]], board=T_board,
               stopped=stopping)
    return log
