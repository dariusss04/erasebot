"""The real FR3 through pylibfranka (no ROS yet).

FrankaArm gives the same state() / step() as SimArm, so follow.run drives both.
The robot lives in its own process (worker): the 1 kHz loop must not share a GIL with the UI,
or Streamlit reruns make it miss ticks and the robot stops. FrankaClient is the UI side of that process.
Later the ROS motion node takes the worker's place.

libfranka arrays are column-major: O_T_EE (16) and the Jacobian (42) are reshaped with col_major.
"""
import gc
import multiprocessing as mp
import queue
import re
import sys
import time
import types

import numpy as np

from . import controller, follow, trajectory

# Collision reflex thresholds (lower, upper): torques Nm, forces N. A reflex stops the robot; recover in the UI.
COLLISION = ([20.0] * 7, [40.0] * 7, [20.0] * 6, [40.0] * 6)
# Free drive (hand guiding with our own controller). A pushing hand is an external force: with the drawing
# thresholds the robot calls it a collision, so free drive gets its own. Damping keeps joints far below their
# speed limit and grows with speed; a soft spring warns before each joint limit.
FREE_COLLISION = ([100.0] * 7, [100.0] * 7, [100.0] * 6, [100.0] * 6)
FREE_DAMPING = np.array([8.0, 8.0, 8.0, 8.0, 3.0, 3.0, 1.5])     # Nm s/rad
FREE_FAST = 1.0          # rad/s: at this joint speed the damping is doubled, at 2 rad/s five times
Q_MIN, Q_MAX = controller.Q_MIN, controller.Q_MAX   # FR3 joint limits, rad
TAU_MAX = controller.TAU_LIMIT / 0.9                               # FR3 joint torque limits, Nm
REPORT_EVERY = 100       # ticks between status updates while a loop runs (10 Hz): shared memory on the robot, cheap
MAX_FORCE = 20.0         # N, any job asking for more is refused
MAX_JOG = 0.2            # m, longest single jog
MAX_DEPTH = 0.008        # m: the spring target never sits deeper than this behind the board
MAX_FRICTION = 3.0       # Nm, most friction compensation a job may ask for
GRIP_SPEED = 0.05        # m/s finger speed
GRIP_FORCE = 30.0        # N on the pen: holds it against 3 to 10 N drawing forces without crushing it
# Grasp "whatever is between the fingers": target 40 mm +-50 mm accepts any width. A narrow tolerance around a
# typed-in diameter made real pens fail the check, and a failed grasp stops squeezing, so the pen fell out.
GRIP_WIDTH, GRIP_TOLERANCE = 0.04, 0.05
EMPTY_GRIP = 0.002       # m: closed narrower than this means nothing was between the fingers
OPEN_MARGIN = 0.005      # m: stop short of fully open; on our Hand the fingers jammed at the end stop


def col_major(a, rows, cols):
    return np.asarray(a, float).reshape(cols, rows).T


def pen_transform(pen_mm):
    """NE_T_EE for set_EE: the pen tip pen_mm beyond the Franka Hand's TCP, along its z."""
    T = np.eye(4)
    T[2, 3] = pen_mm / 1000.0
    return list(T.T.ravel())          # column-major


def eraser_pose(tilt_deg, along_mm, out_mm, around_deg):
    """4x4 pose of the eraser face in the Hand TCP frame (z along the pen). The face centre sits along_mm down the
    pen axis and out_mm away from it, towards around_deg (measured from the Hand's x axis). The eraser axis is tilted
    tilt_deg from the pen axis, towards the same side. EE z = out of the face, so it points into the board."""
    a, p = np.radians(tilt_deg), np.radians(around_deg)
    r, z = np.array([np.cos(p), np.sin(p), 0.0]), np.array([0.0, 0.0, 1.0])
    ze, xe = np.cos(a) * z + np.sin(a) * r, np.cos(a) * r - np.sin(a) * z
    T = np.eye(4)
    T[:3, :3] = np.column_stack([xe, np.cross(ze, xe), ze])
    T[:3, 3] = (along_mm * z + out_mm * r) / 1000.0
    return T


def pen_clearance_mm(T_eraser, pen_mm):
    """How far the pen tip stays off the board while the eraser face lies flat on it. Negative: it would hit."""
    return float((T_eraser[:3, 3] - [0, 0, pen_mm / 1000.0]) @ T_eraser[:3, 2] * 1000.0)


def measure_eraser(R, pen_pos, T_board, pen_mm, out_mm):
    """With the eraser face pressed flat on the board: (tilt_deg, along_mm, around_deg) for eraser_pose.
    R, pen_pos: the pen tip's pose (base frame, m). T_board: board pose, z out of the board. out_mm is measured by
    ruler (pen axis to the face centre); along follows from the face centre lying on the board plane."""
    n, o = T_board[:3, 2], T_board[:3, 3]
    n_h = R.T @ n                                     # board normal in the Hand frame; the eraser axis is -n_h
    tilt = np.degrees(np.arccos(np.clip(-n_h[2], -1, 1)))
    around = np.degrees(np.arctan2(-n_h[1], -n_h[0]))
    r = np.array([np.cos(np.radians(around)), np.sin(np.radians(around)), 0.0])
    hand = pen_pos - R[:, 2] * pen_mm / 1000.0        # the Hand TCP
    along = ((o - hand) @ n - out_mm / 1000.0 * (r @ n_h)) / n_h[2]
    return float(tilt), float(along * 1000.0), float(around)


def teach_eraser(R, pen_pos, T_board, pen_mm, point):
    """With the eraser face flat on the board AND centred on a known point (base frame, m): (tilt_deg, along_mm,
    out_mm, around_deg) for eraser_pose, all four from one pose. The point is where the pen drew a cross, so the
    eraser then lands where the pen draws, whatever the error of the board or pen calibration."""
    hand = pen_pos - R[:, 2] * pen_mm / 1000.0        # the Hand TCP
    p = R.T @ (np.asarray(point, float) - hand)       # face centre in the Hand frame
    axis = -(R.T @ T_board[:3, 2])                    # eraser axis (into the board) in the Hand frame
    tilt = np.degrees(np.arccos(np.clip(axis[2], -1, 1)))
    return float(tilt), float(p[2] * 1000), float(np.hypot(p[0], p[1]) * 1000), float(np.degrees(np.arctan2(p[1], p[0])))


class FrankaArm:
    """One torque-control session. Before start(), state() is a plain read_once."""
    last_q, lost, worst_ms = None, 0, 0.0       # for messages after a session: last joints, lost ticks, slowest tick
    min_rate = 1.0                              # the robot's own view: lowest share of our commands that arrived
    worst_period_ms, behind = 0.0, 0            # longest gap between two robot messages; readOnce found one waiting

    def __init__(self, robot, model, Torques):
        self.robot, self.model, self.Torques = robot, model, Torques
        self.ctrl, self._s, self.f0, self.last_tau = None, None, None, np.zeros(7)

    def start(self):
        FrankaArm.lost, FrankaArm.worst_ms, FrankaArm.min_rate = 0, 0.0, 1.0
        FrankaArm.worst_period_ms, FrankaArm.behind = 0.0, 0
        controller.STATS.update(ticks=0, capped=0, wanted=0.0)
        self.n = 0
        self.ctrl = self.robot.start_torque_control()

    def state(self):
        """The robot state as numpy. During a session also tau_d: the torque the robot really applies (tau_J_d, the
        last command it ACCEPTED), 0 on the first tick. The FR3 checks torque jumps against that, not against what we
        sent: limited against our own last command, a few lost packets add up to controller_torque_discontinuity."""
        if self.ctrl is None:
            s, ticks = self.robot.read_once(), 1
            extra = {}
        else:
            t0 = time.perf_counter()
            s, dur = self.ctrl.readOnce()
            now = time.perf_counter()
            if self.n:                                    # how long since the last message, and was one waiting?
                FrankaArm.worst_period_ms = max(FrankaArm.worst_period_ms, (now - self.read_at) * 1000)
                FrankaArm.behind += (now - t0) < 5e-5
            self.read_at = now                            # the robot's message arrived: our 1 ms starts here
            ticks = max(1, round(dur.to_sec() * 1000))    # 2 means one robot message was skipped
            FrankaArm.lost += ticks - 1
            if self.n > 100:                              # the rate counts the last 100 commands: full after 100 ticks
                FrankaArm.min_rate = min(FrankaArm.min_rate, getattr(s, "control_command_success_rate", 1.0))
            applied = getattr(s, "tau_J_d", None)
            extra = {"tau_d": np.zeros(7) if self.n == 0 else np.array(applied if applied is not None else self.last_tau)}
            self.n += 1
        self._s = s
        FrankaArm.last_q = np.array(s.q)               # for the error message if the robot stops
        T = col_major(s.O_T_EE, 4, 4)
        return dict(q=np.array(s.q), dq=np.array(s.dq), J=col_major(self.model.zero_jacobian(s), 6, 7),
                    pos=T[:3, 3].copy(), R=T[:3, :3].copy(), coriolis=np.array(self.model.coriolis(s)), ticks=ticks,
                    **extra)

    def step(self, tau, last=False):
        """Send one torque command. last=True ends the session by dropping the control object: its destructor sends
        StopMove (cancelMotion). Never motion_finished=True: on our FR3 (system 5.9.0, libfranka 0.21.3) a session
        ended that way left torque mode stuck, and every later session hung at its first readOnce until a full
        restart (4 of 4 times, 2026-11-23). Sessions ended by StopMove or by the program closing never did. The
        next session must be in a new program (FrankaClient's one_session), or the robot may reject it ("Idle")."""
        if self.ctrl is not None and hasattr(self, "read_at"):
            FrankaArm.worst_ms = max(FrankaArm.worst_ms, (time.perf_counter() - self.read_at) * 1000)
        self.ctrl.writeOnce(self.Torques(list(tau)))
        self.last_tau = tau
        if last:
            self.ctrl = None

    def contact_force(self, normal):
        """Estimated pressing force along the board normal, zeroed at the first reading (follow.run tares it again
        before each stroke). O_F_ext_hat_K is the force the robot exerts, so pressing reads negative along the
        normal: flipped here. On our FR3 (2026-11-30) a 7.6 N press (spring law) read -6.9 N before the flip."""
        f = np.array(self._s.O_F_ext_hat_K[:3])
        if self.f0 is None:
            self.f0 = f
        return float(-(f - self.f0) @ normal)


def diagnose(cmd, error, q=None):
    """The error as a short report: what stopped, then one line per check with a verdict (markdown list)."""
    text = str(error)
    reflex = re.findall(r'"([a-z_]+)"', text)
    head = f"**{cmd} stopped: {', '.join(reflex)}**" if reflex else f"**{cmd} stopped:** {text}"
    lines = []
    if q is not None:
        room = np.degrees(np.minimum(q - Q_MIN, Q_MAX - q))
        j = int(np.argmin(room))
        verdict = "**too close, a pose problem**" if room[j] < 5 else "far enough, not the cause"
        lines.append(f"Joints: joint {j + 1} closest to its limit, {room[j]:.0f}° left: {verdict}. "
                     f"All (deg): {np.round(np.degrees(q)).astype(int).tolist()}")
    late = FrankaArm.lost > 0 or FrankaArm.worst_ms > 0.5 or FrankaArm.worst_period_ms > 1.5
    lines.append(f"Timing: our compute up to {FrankaArm.worst_ms:.2f} ms (budget about 0.3), longest gap between robot "
                 f"messages {FrankaArm.worst_period_ms:.1f} ms (should be 1), {FrankaArm.lost} skipped, "
                 f"{FrankaArm.behind} times behind: "
                 + ("**the PC answered late**" if late else "fine, not the cause"))
    rate = FrankaArm.min_rate
    lines.append(f"Network: the robot received at least {100 * rate:.0f} % of our commands in time: "
                 + ("**commands got lost or late between PC and robot** (network card, cable, or this PC pausing)"
                    if rate < 0.99 else "fine"))
    st = controller.STATS
    if st["ticks"]:
        pct = 100 * st["capped"] / st["ticks"]
        lines.append(f"Torque steps: capped in {pct:.0f} % of {st['ticks']} ticks, biggest wanted {st['wanted']:.2f} Nm "
                     f"(cap {controller.MAX_DTAU}): "
                     + ("**the motion asks for fast torque changes**" if pct > 10 else "smooth, not the cause"))
    return head + "".join(f"\n- {line}" for line in lines)


def free_torque(q, dq):
    """Hand-guiding torque on top of the robot's gravity compensation: speed-dependent damping plus a soft
    spring in the last LIMIT_MARGIN before each joint limit."""
    damping = -FREE_DAMPING * (1 + (dq / FREE_FAST) ** 2) * dq
    return np.clip(damping + controller.limit_torque(q), -TAU_MAX / 2, TAU_MAX / 2)     # the wrist takes only 12 Nm


def free_drive(arm, stop, report):
    """Gravity is compensated by the robot; we add damping and limit springs, so the arm can be guided by hand."""
    arm.robot.set_collision_behavior(*FREE_COLLISION)
    try:
        arm.start()
        tau, i = np.zeros(7), 0
        while True:
            s = arm.state()
            last = stop.is_set()
            tau = controller.rate_limit(s["coriolis"] + free_torque(s["q"], s["dq"]), s.get("tau_d", tau))
            arm.step(tau, last)
            if i % REPORT_EVERY == 0 or last:
                report(mode="free drive", pos=s["pos"], R=s["R"], q=s["q"])
            if last:
                return
            i += 1
    finally:
        try:
            arm.robot.set_collision_behavior(*COLLISION)
        except Exception:                             # robot in a reflex: "recover" sets them again
            pass


# Top speeds the robot process accepts, whatever the UI or a settings file asks for. They equal the fastest the
# app itself ever sends (100 % speed, widest slider), so normal use never hits them.
MAX_V_CONTACT, MAX_V_FREE, MAX_V_PRESS, MAX_ACCEL = 0.15, 0.25, 0.02, 0.5   # m/s, m/s, m/s, m/s^2
MAX_V_JOG, MAX_V_LIFT, MAX_TURN, MAX_V_JOINT = 0.1, 0.05, 0.5, 0.3           # m/s, m/s, rad/s, rad/s


def check_speed(name, value, top):
    if not 0 < float(value) <= top:
        raise ValueError(f"{name} {value} is outside 0 to {top}")


def jog(arm, delta, stop, report, v=0.05, settle_s=0.3):
    """Move the tool by delta (m, base frame) at v m/s in a straight line, keeping its orientation. Stiff in every
    direction (1000 N/m), so a contact pushes back softly instead of stopping the robot."""
    check_speed("jog speed", v, MAX_V_JOG)
    if np.linalg.norm(delta) > MAX_JOG:
        raise ValueError(f"jog of {np.linalg.norm(delta) * 1000:.0f} mm is longer than {MAX_JOG * 1000:.0f} mm")
    s = arm.state()
    path = trajectory._line(s["pos"], s["pos"] + np.asarray(delta, float), v, 5 * v, 0.001)   # 0.2 s to full speed
    vel = np.gradient(path, 0.001, axis=0) if len(path) > 1 else np.zeros_like(path)
    K = controller.stiffness(np.eye(3), k_plane=1000.0, k_normal=1000.0)
    D = controller.damping(K)
    R, q_rest = s["R"], s["q"]
    n = len(path) + int(settle_s * 1000)                # hold the end a moment so the arm settles on it
    controller.warm_up(s, K, D)
    arm.start()
    i, tau = 0, np.zeros(7)
    while True:
        s = arm.state()
        k = min(i, len(path) - 1)
        tau = controller.torque(s["q"], s["dq"], s["J"], s["pos"], s["R"], s["coriolis"], path[k], R, K, D,
                                q_rest, s.get("tau_d", tau), v_d=vel[k] if i < len(path) else np.zeros(3))
        last = i >= n - 1 or stop.is_set()
        arm.step(tau, last)
        if i % REPORT_EVERY == 0 or last:
            report(mode="moving", pos=s["pos"], R=s["R"], q=s["q"])
        if last:
            return
        i += s.get("ticks", 1)


Q_HOME = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])   # Franka's "ready" pose
K_JOINT = np.array([600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0])   # Nm/rad, libfranka's joint impedance example
D_JOINT = np.array([50.0, 50.0, 50.0, 50.0, 30.0, 25.0, 15.0])         # Nm s/rad


MAX_K_JOINT, MAX_K_NULL = 1500.0, 100.0                                   # Nm/rad, refused above


def joint_gains(k, top, what):
    """7 joint stiffnesses from a job, checked; damping is 2 sqrt(k), which gives libfranka's example values."""
    k = np.asarray(k, float)
    if k.shape != (7,) or np.any(k < 0) or np.any(k > top):
        raise ValueError(f"{what} needs 7 values from 0 to {top:.0f} Nm/rad, got {k.tolist()}")
    return k, 2 * np.sqrt(k)


# FR3 kinematics (Franka's modified DH table) for the target of Go home: where the tool point is at given joints.
_DH = ((0.0, 0.333, 0.0), (0.0, 0.0, -np.pi / 2), (0.0, 0.316, np.pi / 2), (0.0825, 0.0, np.pi / 2),
       (-0.0825, 0.384, -np.pi / 2), (0.0, 0.0, np.pi / 2), (0.088, 0.0, np.pi / 2))   # (a, d, alpha) per joint
FLANGE, HAND_TCP = 0.107, 0.1034


def tool_position(q, tool_mm=0.0):
    """Base-frame position (m) of the tool point (tool_mm beyond the Franka Hand TCP, along the flange's z) at
    joints q. The Hand's -45 deg turn about z does not move a point on that axis, so it is left out."""
    T = np.eye(4)
    for (a, d, alpha), th in zip(_DH, q):
        ca, sa, ct, st = np.cos(alpha), np.sin(alpha), np.cos(th), np.sin(th)
        T = T @ np.array([[ct, -st, 0, a], [st * ca, ct * ca, -sa, -d * sa], [st * sa, ct * sa, ca, d * ca],
                          [0, 0, 0, 1.0]])
    return T[:3, 3] + T[:3, 2] * (FLANGE + HAND_TCP + tool_mm / 1000.0)


def go_home(arm, stop, report, v=0.3, lift_v=0.05, settle_s=0.5, k_joint=None, q_target=None, tool_mm=0.0):
    """To the ready pose (or q_target) without sweeping near the board: straight up to the target's height, across
    at that height while the posture springs pull the elbow towards the target joints, then the last joint
    correction there, high above the board. A joint-space move straight from the erase pose dipped the pen about
    6 cm below the board (FK check, 2026-12-01). One torque session. tool_mm: the tool length set with set_EE."""
    check_speed("home speed", v, MAX_V_JOINT)
    check_speed("lift speed", lift_v, MAX_V_LIFT)
    Q = Q_HOME if q_target is None else np.asarray(q_target, float)
    if Q.shape != (7,) or np.any(Q < Q_MIN) or np.any(Q > Q_MAX):
        raise ValueError(f"target joints {np.round(np.degrees(Q), 1).tolist()} deg are outside the FR3's limits")
    move_to(arm, stop, report, tool_position(Q, tool_mm), None, q_rest=Q, v=lift_v, clear_m=0.0, settle_s=0.3,
            then_q=Q, v_joint=v, k_joint=k_joint, joint_settle_s=settle_s)


def move_to(arm, stop, report, pos, R=None, q_rest=None, v=0.05, turn_speed=0.3, clear_m=0.15, settle_s=0.5,
            then_q=None, v_joint=0.3, k_joint=None, joint_settle_s=0.5):
    """Move the tool to a position (base frame, m) and orientation R (None: keep the present one) without sweeping
    low: straight up to clear_m above the target, across at that height while turning into R, then straight down.
    A joint-space move to a pose near the board swings the tool in an arc and hit the table (2026-11-30).
    q_rest: posture the elbow is pulled to, blended in along the path (all at once yanked the arm at the start).
    then_q: afterwards, in the same session, a min-jerk joint move to these joints (Go home's last correction)."""
    check_speed("move speed", v, MAX_V_JOG)
    check_speed("turn speed", turn_speed, MAX_TURN)
    check_speed("joint speed", v_joint, MAX_V_JOINT)
    from scipy.spatial.transform import Rotation, Slerp
    pos = np.asarray(pos, float)
    s = arm.state()
    p0, R0, q0 = s["pos"], s["R"], s["q"]
    R = R0 if R is None else np.asarray(R, float)
    z_safe = max(p0[2], pos[2] + clear_m)
    up = trajectory._line(p0, [p0[0], p0[1], z_safe], v, 5 * v, 0.001)
    across = trajectory._line(up[-1], [pos[0], pos[1], z_safe], v, 5 * v, 0.001)
    angle = np.linalg.norm(controller.orientation_error(R, R0))
    n = max(len(across), int(max(1.0, angle / turn_speed) * 1000))           # long enough for the turn too
    across = np.column_stack([np.interp(np.linspace(0, len(across) - 1, n), np.arange(len(across)), across[:, k])
                              for k in range(3)])
    u = np.linspace(0, 1, n)
    turn = Slerp([0, 1], Rotation.from_matrix([R0, R]))(10 * u**3 - 15 * u**4 + 6 * u**5).as_matrix()
    down = trajectory._line(across[-1], pos, v / 2, 2.5 * v, 0.001)
    path = np.vstack([up, across, down])
    rots = np.concatenate([np.repeat(R0[None], len(up), axis=0), turn, np.repeat(R[None], len(down), axis=0)])
    vel = np.gradient(path, 0.001, axis=0)
    K = controller.stiffness(np.eye(3), k_plane=1000.0, k_normal=1000.0)
    D = controller.damping(K)
    q_goal = q0 if q_rest is None else np.asarray(q_rest, float)
    Kj, Dj = (K_JOINT, D_JOINT) if k_joint is None else joint_gains(k_joint, MAX_K_JOINT, "Go home stiffness")
    total = len(path) + int(settle_s * 1000)
    controller.warm_up(s, K, D)
    arm.start()
    i, tau, j0 = 0, np.zeros(7), None
    while True:
        s = arm.state()
        if i < total:                                 # Cartesian: up, across, down, settle
            k = min(i, len(path) - 1)
            q_r = q0 + (q_goal - q0) * (k / (len(path) - 1) if len(path) > 1 else 1.0)
            tau = controller.torque(s["q"], s["dq"], s["J"], s["pos"], s["R"], s["coriolis"], path[k], rots[k], K, D,
                                    q_r, s.get("tau_d", tau), v_d=vel[k] if i < len(path) else np.zeros(3))
            last = stop.is_set() or (i >= total - 1 and then_q is None)
        else:                                         # then the joints, along a min-jerk joint path
            if j0 is None:
                qa, j0 = s["q"], i
                T = max(1.0, 1.875 * np.abs(then_q - qa).max() / v_joint)   # a min-jerk peak is 1.875 x the mean
            w = min(1.0, (i - j0) / 1000 / T)
            q_d = qa + (then_q - qa) * (10 * w**3 - 15 * w**4 + 6 * w**5)
            dq_d = (then_q - qa) * (30 * w**2 - 60 * w**3 + 30 * w**4) / T if w < 1 else np.zeros(7)
            tau = controller.rate_limit(Kj * (q_d - s["q"]) + Dj * (dq_d - s["dq"]) + s["coriolis"],
                                        s.get("tau_d", tau))
            last = stop.is_set() or (i - j0) / 1000 >= T + joint_settle_s
        arm.step(tau, last)
        if i % REPORT_EVERY == 0 or last:
            report(mode="moving", pos=s["pos"], R=s["R"], q=s["q"])
        if last:
            return
        i += s.get("ticks", 1)


def draw(arm, job, stop, report):
    """job: T_board (4x4, m, z out of the board), polylines (board m), force (N), motion (dict), k_normal,
    optional turn_speed (rad/s) for turning the tool onto the board at the start,
    optional mode ("drawing" or "erasing", shown in the UI), optional air_m: run that far above the board, no contact.
    Erasing is drawing with the eraser face as the tool (the worker sets it from job["ee"])."""
    for key, top in (("v_contact", MAX_V_CONTACT), ("v_free", MAX_V_FREE), ("v_press", MAX_V_PRESS), ("accel", MAX_ACCEL)):
        if key in job.get("motion", {}):
            check_speed(key, job["motion"][key], top)
    if "turn_speed" in job:
        check_speed("turn speed", job["turn_speed"], MAX_TURN)
    if not 0 < job["force"] <= MAX_FORCE:
        raise ValueError(f"force {job['force']} N is outside 0 to {MAX_FORCE} N")
    k_plane, k_rot = job.get("k_plane", 1000.0), job.get("k_rot", 30.0)
    if not (100 <= job["k_normal"] <= 3000 and 100 <= k_plane <= 3000 and 1 <= k_rot <= 100):
        raise ValueError(f"gains outside the safe range: {job['k_normal']}, {k_plane} N/m (100 to 3000), "
                         f"{k_rot} Nm/rad (1 to 100)")
    k_null = joint_gains(job.get("k_null", [10.0] * 7), MAX_K_NULL, "Posture stiffness")[0]
    friction = job.get("friction_nm", 0.0)
    if not 0 <= friction <= MAX_FRICTION:
        raise ValueError(f"friction help {friction} Nm is outside 0 to {MAX_FRICTION} Nm")
    m = trajectory.Motion(**job.get("motion", {}))
    k_normal = max(job["k_normal"], job["force"] / MAX_DEPTH)   # 15 N at 600 N/m would aim 25 mm into the board
    m.depth_m = job["force"] / k_normal
    if job.get("air_m"):
        m.depth_m, m.near_m = -job["air_m"], max(m.near_m, job["air_m"] + 0.01)
    mode = job.get("mode", "drawing")

    def tick(i, n, pos, f):
        if i % REPORT_EVERY == 0:
            report(mode=mode, progress=i / n, pos=pos, force=f)
        return stop.is_set()

    T = np.asarray(job["T_board"])
    loop = job.get("force_loop", False) and not job.get("air_m")     # an air test must never search for the board
    approach = job.get("approach", True)              # False: start right here, keep this angle and posture
    log = follow.run(arm, job["polylines"], T, m, k_normal, on_tick=tick,
                     turn_speed=job.get("turn_speed", 0.5), k_plane=k_plane, k_rot=k_rot,
                     force_target=job["force"] if loop else None, max_force=MAX_FORCE, friction_nm=friction,
                     k_null=k_null, approach=approach)
    c = log["contact"]
    n = len(c) // 20 * 20                             # 20 ms means for the UI chart: single ticks are noisy
    tip = (log["pos"] - T[:3, 3]) @ T[:3, 2] * 1000   # mm from the calibrated surface, + = in front of it
    # Where the pen really drew: the measured tip while pressing, in DrawBot board mm (x right, y down). The erase
    # area comes from this, not from the plan or the SVG placement.
    pressed = c & (log["force"] > 0.3)
    xy = ((log["pos"] - T[:3, 3]) @ T[:3, :2])[pressed if pressed.any() else c] * [1000, -1000]
    drawn = [*xy.min(axis=0).round(1).tolist(), *xy.max(axis=0).round(1).tolist()] if len(xy) else None
    report(mode="idle", progress=1.0, done={
        "id": time.time(), "drawn_mm": drawn if mode == "drawing" else None,
        "stopped": bool(log["stopped"]), "duration_s": float(log["t"][-1]),
        "lost": FrankaArm.lost, "worst_ms": FrankaArm.worst_ms, "min_rate": FrankaArm.min_rate,
        "capped_pct": 100 * controller.STATS["capped"] / max(1, controller.STATS["ticks"]),
        "wanted_nm": controller.STATS["wanted"],
        "mean_force": float(log["force"][c].mean()) if c.any() else None,
        "height": {"min": float(tip[c].min()), "max": float(tip[c].max()), "target": -m.depth_m * 1000,
                   "tilt_deg": float(np.degrees(log["err"][c].max())),
                   "extra_mm": float(log["extra"][c].max() * 1000) if loop else None} if c.any() else None,
        "t": log["t"][:n:20].tolist(), "force": log["force"][:n].reshape(-1, 20).mean(axis=1).tolist(),
        "tip_mm": [float(h) if on else None for h, on in zip(tip[:n].reshape(-1, 20).mean(axis=1), c[:n:20])],
        "contact": c[:n:20].tolist()})                # tip only while pressing: hover heights would squash the chart


LIVE_MODES = ("drawing", "erasing", "teaching", "moving", "free drive")
LIVE_SIZE = 23           # seq, mode, progress, force, pos 3, R 9, q 7


def live_write(live, mode, progress=None, force=None, pos=None, R=None, q=None):
    """Status from inside a session into shared memory: no queue, no pickling, no helper thread waking up while the
    1 kHz loop waits for the robot (it holds Python's lock then)."""
    live[1], live[2] = LIVE_MODES.index(mode), np.nan if progress is None else progress
    live[3] = np.nan if force is None else force
    for off, v in ((4, pos), (7, R), (16, q)):
        if v is not None:
            live[off:off + np.size(v)] = np.ravel(v).tolist()
    live[0] += 1                                       # last: the reader sees a new number only once all is written


def live_read(live):
    v = list(live)
    kv = {"mode": LIVE_MODES[int(v[1])], "pos": v[4:7], "R": np.reshape(v[7:16], (3, 3)).tolist(), "q": v[16:23]}
    if v[2] == v[2]:
        kv["progress"] = v[2]
    if v[3] == v[3]:
        kv["force"] = v[3]
    return int(v[0]), kv


def worker(ip, cmds, out, stop, realtime=True, one_session=False, live=None):
    """Owns the robot (ip "sim": the MuJoCo stand-in). Commands from cmds: ("pen", mm), ("free_drive", None),
    ("jog", {"delta": [dx, dy, dz] m, "v": m/s}), ("go_home", {"v": rad/s, "lift_v": m/s}), ("draw", job), ("recover", None), ("home", None), ("open", None), ("grasp", None), ("ink", None),
    ("quit", None). Status dicts go to out.
    stop (Event) ends free drive or lifts the pen during a drawing.
    one_session: end the process after one torque session (free drive, jog, draw). On our FR3 a second torque session
    in the same program hangs at its first readOnce, even on a fresh connection, while one session per program works
    (2026-11-23). FrankaClient then starts a fresh worker for the next command."""
    # The queue's feeder thread shares the GIL with the 1 kHz loop. Python switches threads every 5 ms by default,
    # so a busy feeder thread could hold the loop for 5 ticks: communication_constraints_violation.
    sys.setswitchinterval(0.0001)

    def report(**kv):
        kv = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kv.items()}
        out.put(kv)

    def session_report(**kv):
        """In a session: progress to shared memory if there is any; results and errors still through the queue."""
        if live is not None and kv.get("mode") in LIVE_MODES and "done" not in kv:
            live_write(live, **kv)
        else:
            report(**kv)

    report(mode="connecting")         # starts the queue's sender thread now, before Robot() makes this thread real-time

    try:
        if ip == "sim":
            from . import simrobot as plf
        else:
            import pylibfranka as plf
    except ImportError:
        report(mode="offline", error="pylibfranka is not installed here. Run the UI on the Linux PC connected to the robot.")
        return
    pen_mm = None

    def connect():
        """A fresh connection with our settings. On our FR3 a second torque session on the same connection hangs
        at its first readOnce (or is rejected), while every first session works (2026-11-23). So each torque session
        gets its own connection. Pen length and collision thresholds belong to a connection: set them again."""
        r = plf.Robot(ip, plf.RealtimeConfig.kEnforce if realtime else plf.RealtimeConfig.kIgnore)
        r.set_collision_behavior(*COLLISION)
        if pen_mm is not None:
            r.set_EE(pen_transform(pen_mm))
        if hasattr(r, "on_frame"):
            r.on_frame = lambda jpg: out.put({"frame": jpg})
        return r, r.load_model()

    try:
        robot, model = connect()
    except Exception as e:
        report(mode="offline", error=f"Could not connect to {ip}: {e}")
        return
    # The sender thread exists already (report above), at normal priority and on any core. Robot() has made this
    # thread SCHED_FIFO 99; realtime_priority() pins it to one core and locks memory.
    report(mode="idle", connected=ip, rt=realtime_priority() if realtime and ip != "sim" else None)
    gripper = None

    def hand():
        """The Franka Hand has its own connection. Opened on first use, so an arm without a hand still works."""
        nonlocal gripper
        gripper = gripper or plf.Gripper(ip)
        return gripper

    def report_gripper(ok, what):
        g = hand().read_once()
        kv = {"gripper": {"width_mm": g.width * 1000, "grasped": g.is_grasped}}
        if not ok:
            kv["error"] = f"Gripper: {what} failed. If it never homed since power-on, home it in Desk."
        report(**kv)

    while True:
        try:
            cmd, arg = cmds.get(timeout=0.1)
        except queue.Empty:
            try:
                s = FrankaArm(robot, model, plf.Torques).state()
                report(pos=s["pos"], R=s["R"], q=s["q"])     # no mode: an error stays shown until recover
            except Exception as e:
                report(error=f"Reading the robot failed: {e}")
            continue
        if cmd == "quit":
            return
        stop.clear()
        try:
            if cmd == "pen":
                robot.set_EE(pen_transform(arg))
                pen_mm = arg
                report(pen_mm=arg)
            elif cmd == "home":
                report_gripper(hand().homing(), "homing")
            elif cmd in ("open", "grasp"):
                g = hand()
                max_width = g.read_once().max_width
                if max_width < 0.01:                  # not homed since power-on: it doesn't know how far it opens
                    report(error="Gripper not homed since power-on. Take the pen out, then click Home gripper.")
                elif cmd == "open":
                    report_gripper(g.move(max_width - OPEN_MARGIN, GRIP_SPEED), "open")
                elif not g.grasp(GRIP_WIDTH, GRIP_SPEED, GRIP_FORCE, GRIP_TOLERANCE, GRIP_TOLERANCE):
                    report_gripper(False, "grasp")
                elif g.read_once().width < EMPTY_GRIP:
                    report_gripper(True, "")
                    report(error="Gripper closed on nothing. Open, hold the pen between the fingertips, Grasp again.")
                else:
                    report_gripper(True, "grasp")
            elif cmd == "ink":                        # simulation only: where the pen left ink, for the simulated camera
                report(ink=[[float(c) for c in p] for p in getattr(robot, "ink", [])], ink_t=time.time())
            elif cmd == "recover":
                robot.automatic_error_recovery()
                robot.set_collision_behavior(*COLLISION)
                report(mode="idle", error=None)
            elif cmd in ("free_drive", "draw", "jog", "go_home", "go_pose"):
                robot = model = None                  # close the old connection first: one per torque session
                robot, model = connect()
                ee = arg.get("ee") if cmd == "draw" else None
                if ee is not None:                    # erasing: the eraser face is the tool for this session
                    robot.set_EE(list(np.asarray(ee, float).T.ravel()))
                gc.disable()                          # a garbage collection pause can cost several ticks
                try:
                    arm = FrankaArm(robot, model, plf.Torques)
                    r = session_report
                    {"free_drive": lambda: free_drive(arm, stop, r), "draw": lambda: draw(arm, arg, stop, r),
                     "jog": lambda: jog(arm, arg["delta"], stop, r, v=arg.get("v", 0.05)),
                     "go_home": lambda: go_home(arm, stop, r, tool_mm=pen_mm or 0.0, **(arg or {})),
                     "go_pose": lambda: move_to(arm, stop, r, **arg)}[cmd]()
                finally:
                    arm = None                        # the next session's connect() must be the only connection
                    gc.enable()
                    if ee is not None:                # positions shown between sessions are the pen tip's again
                        try:
                            robot.set_EE(pen_transform(pen_mm or 0.0))
                        except Exception:             # robot in a reflex: the next connect() sets the pen anyway
                            pass
                # "finished" with a time stamp: the camera erase loop in the UI waits for it (mode "idle" alone is
                # also what the status says before a command has even started)
                report(mode="idle", finished={"cmd": cmd, "t": time.time()})
                if one_session:
                    report(session_over=True)
                    return
        except Exception as e:                        # reflexes and control errors land here
            report(mode="error", error=diagnose(cmd, e, FrankaArm.last_q))
            if one_session and cmd in ("free_drive", "draw", "jog", "go_home", "go_pose"):
                report(session_over=True)
                return


def realtime_priority():
    """Run this process on its own CPU core at real-time priority. Without it Linux can pause the 1 kHz loop for
    the browser or Streamlit, and late answers make the FR3 stop with random torque_discontinuity, velocity or
    communication errors. Returns a line for the UI saying what worked."""
    import os
    notes = []
    try:
        core = max(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {core})
        notes.append(f"own CPU core {core}")
    except (AttributeError, OSError) as e:
        notes.append(f"no own core ({e})")
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        notes.append("memory locked" if libc.mlockall(3) == 0 else "memory NOT locked")   # current and future pages
    except OSError:
        notes.append("memory NOT locked (no libc)")
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(99))   # what Robot(kEnforce) sets anyway
        notes.append("real-time priority on")
    except (AttributeError, OSError, PermissionError) as e:
        notes.append(f"real-time priority NOT set ({e}): add the user to the realtime group, see the README")
    return ", ".join(notes)


class FrankaClient:
    """UI side: starts the worker process and keeps the latest status."""

    def __init__(self):
        self.proc, self.status, self.ip, self.pen, self.respawn = None, {"mode": "offline"}, None, None, False

    def connect(self, ip, realtime=True, one_session=None):
        """one_session (default: real robot yes, simulation no): a fresh worker process per torque session."""
        self.close()
        self.ip, self.realtime = ip, realtime
        self.one_session = ip != "sim" if one_session is None else one_session
        self.status = {"mode": "connecting"}
        self._spawn()

    def _spawn(self):
        ctx = mp.get_context("spawn")                 # no fork: the UI process has threads
        self.cmds, self.out, self.stop = ctx.Queue(), ctx.Queue(), ctx.Event()
        self.live, self.live_seq = ctx.RawArray("d", LIVE_SIZE), 0
        self.proc = ctx.Process(target=worker, args=(self.ip, self.cmds, self.out, self.stop, self.realtime,
                                                     self.one_session, self.live), daemon=True)
        # Spawn re-runs the parent's __main__ in the child. Under Streamlit that is the whole UI page, so hide it.
        main = sys.modules["__main__"]
        sys.modules["__main__"] = types.ModuleType("__main__")
        try:
            self.proc.start()
        finally:
            sys.modules["__main__"] = main
        self.respawn = False
        if self.pen is not None:
            self.cmds.put(("pen", self.pen))          # the new robot connection needs the pen length again

    def alive(self):
        return self.proc is not None and self.proc.is_alive()

    def send(self, cmd, arg=None):
        if cmd == "pen":
            self.pen = arg
        if self.respawn:                              # the last session ended its process: start the next one now
            self.proc.join(timeout=5)
            self._spawn()
        self.cmds.put((cmd, arg))

    def halt(self):
        """Stop free drive, or lift the pen and stop a drawing."""
        if self.alive():
            self.stop.set()

    def poll(self):
        """Merge all waiting status messages. A finished drawing stays in status["done"] until the next one.
        Live session values first: the queue's messages (the result, idle) are newer than any of them."""
        if self.proc is not None:
            seq, kv = live_read(self.live)
            if seq != self.live_seq:
                self.live_seq = seq
                if kv["mode"] in ("drawing", "erasing"):
                    self.status.pop("done", None)
                self.status.update(kv)
        while self.proc is not None:
            try:
                msg = self.out.get_nowait()
            except queue.Empty:
                break
            if msg.get("mode") in ("drawing", "erasing"):
                self.status.pop("done", None)
            if "gripper" in msg and "error" not in msg and str(self.status.get("error")).startswith("Gripper"):
                self.status.pop("error")              # a gripper action worked: its old error is solved
            self.respawn = self.respawn or msg.pop("session_over", False)
            self.status.update(msg)
        if self.respawn and not self.proc.is_alive():
            self._spawn()                             # keep a connection for position readings between sessions
        elif self.proc is not None and not self.proc.is_alive() and self.status.get("mode") != "offline":
            self.status["mode"] = "offline"
        return self.status

    def close(self):
        if self.alive():
            self.stop.set()
            self.send("quit")
            self.proc.join(timeout=3)
            if self.proc.is_alive():
                self.proc.terminate()
        self.proc, self.ip, self.pen, self.respawn = None, None, None, False
        self.status = {"mode": "offline"}
