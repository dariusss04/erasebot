"""Dry run: try a move in the MuJoCo simulator, with the real board in it, before the real robot makes it.

The app calls check() before Go home and Go to erase pose. It runs the very same function the robot process will
run (franka.go_home / franka.move_to, same controller) on a simulated FR3 that starts at the robot's current joints.
In the simulated world:
  board   a box placed by the 3-point touch (T_board), the touched size plus BOARD_MARGIN_M on each side (the real
          board reaches past the marker corners), BOARD_THICK_M deep behind the surface
  table   the floor at the height of the robot's base (the FR3 stands on the table)
  tool    the pen (pen length from the app), the eraser pad (eraser numbers from the app), the Franka Hand and its
          fingers as two boxes (approximate). The camera mount is not modelled.
Every few ticks the distance from each robot part to the board and the table is read. A part touching either one
-> not safe: the app does not send the move. Closer than WARN_M -> safe, with a warning.

The obstacles report contacts up to LOOK_M away without pushing back (MuJoCo's margin with an equal gap), so the
simulated motion is exactly the undisturbed one.
"""
import threading
import time

import mujoco
import numpy as np

from . import franka, sim, simrobot

LOOK_M = 0.05             # distances are measured up to this far
WARN_M = 0.02             # closer than this: warn
BOARD_MARGIN_M = 0.05     # board beyond the touched corners, each side
BOARD_THICK_M = 0.03
HAND_HALF = (0.03, 0.10, 0.033)      # Franka Hand body, half sizes, Hand frame (x, y = finger direction, z)
FINGERS_HALF = (0.012, 0.02, 0.022)  # closed fingertips around the pen
STAND = ("base", "fr3_link0", "fr3_link1")   # stand on the table: their contact with it is not a collision
CHECK_EVERY = 5                       # ticks


def _quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def build_model(T_board=None, size_m=None):
    """FR3 with pen, eraser pad, Hand and the board. T_board: the app's board pose, board.to_robot(touch) (base
    frame, m): origin at the touched top-left corner, x along the top edge, y up, z out of the board, so the touched
    area spans x 0..width and y -height..0. size_m = (width, height) of the touched area."""
    spec = mujoco.MjSpec.from_file(str(sim.FR3_XML))
    flange = spec.body("fr3_link7").add_body(name="tool_body", pos=[0, 0, 0.107])
    L = sim.HAND_TCP + 0.1
    flange.add_geom(name="tool", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[sim.PEN_RADIUS, L / 2, 0], pos=[0, 0, L / 2])
    flange.add_site(name="tcp", pos=[0, 0, L + sim.PEN_RADIUS])
    flange.add_geom(name="eraser", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[sim.ERASER_RADIUS, 0.005, 0],
                    contype=0, conaffinity=0)
    turn = [np.cos(-np.pi / 8), 0, 0, np.sin(-np.pi / 8)]                  # the Hand sits -45 deg about the flange z
    flange.add_geom(name="hand", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(HAND_HALF), pos=[0, 0, HAND_HALF[2]],
                    quat=turn)
    flange.add_geom(name="fingers", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(FINGERS_HALF), quat=turn,
                    pos=[0, 0, sim.HAND_TCP + 0.01 - FINGERS_HALF[2]])
    if T_board is not None:
        T = np.asarray(T_board, float)
        w, h = size_m
        centre = T[:3, :3] @ np.array([w / 2, -h / 2, -BOARD_THICK_M / 2]) + T[:3, 3]   # y up: the board is at -y
        spec.worldbody.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, quat=_quat(T[:3, :3]),
                                size=[w / 2 + BOARD_MARGIN_M, h / 2 + BOARD_MARGIN_M, BOARD_THICK_M / 2])
    else:                                          # no board touched yet: a tiny one far away, SimArm needs a "board"
        spec.worldbody.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[5, 5, -1], size=[0.01] * 3)
    for body in spec.bodies:
        body.gravcomp = 1
    m = spec.compile()
    m.opt.timestep = 0.001
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE      # set_pen moves the pen after compiling
    m.actuator_gainprm[:, 0] = 1                                     # torque interface, as in sim.build_model
    m.actuator_biasprm[:] = 0
    m.actuator_ctrlrange[:] = m.actuator_forcerange
    m.dof_frictionloss[:] = 0
    for name in ("board", "floor"):                # report contacts LOOK_M away, but never push before touching
        g = m.geom(name).id
        m.geom_margin[g] = m.geom_gap[g] = LOOK_M
    return m


class DryArm(sim.SimArm):
    """SimArm that records, every CHECK_EVERY ticks, the closest distance of each part to the board and table."""

    def __init__(self, model):
        super().__init__(model)
        self.obstacles = {model.geom("board").id: "board", model.geom("floor").id: "table"}
        self.closest = {}                          # (part, obstacle) -> (distance m, time s)
        self.ticks = 0

    def part(self, geom):
        name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
        if name in ("tool", "eraser", "hand", "fingers"):
            return {"tool": "pen"}.get(name, name)
        return mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[geom])

    def step(self, tau, last=False):
        super().step(tau, last)
        self.ticks += 1
        if self.ticks % CHECK_EVERY == 0:
            self.scan()

    def scan(self):
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.obstacles:
                    part = self.part(b)
                    if part in STAND and self.obstacles[a] == "table":
                        continue
                    key = (part, self.obstacles[a])
                    if key not in self.closest or c.dist < self.closest[key][0]:
                        self.closest[key] = (float(c.dist), self.ticks / 1000.0)


def check(cmd, args, q_now, T_board=None, size_m=None, pen_mm=0.0, eraser_T=None):
    """Dry run of a robot command: "go_home" (args as for the worker's go_home) or "go_pose" (args of move_to).
    Returns dict(ok, warn, message, closest: [(part, obstacle, mm), ...], seconds, robot_s)."""
    t0 = time.time()
    q_now = np.asarray(q_now, float)
    if q_now.shape != (7,) or np.any(q_now < franka.Q_MIN) or np.any(q_now > franka.Q_MAX):
        raise ValueError(f"start joints {np.round(q_now, 3).tolist()} are not a real FR3 pose")
    arm = DryArm(build_model(T_board, size_m))
    arm.set_pen(sim.HAND_TCP + pen_mm / 1000.0)                      # the pen tip is the tool point, as on the robot
    if eraser_T is not None:                                         # the eraser pad, without moving the tool point
        T = np.asarray(eraser_T, float)
        g = arm._eraser(True)
        arm.m.geom_sameframe[g] = 0
        arm.m.geom_pos[g] = np.array([0, 0, sim.HAND_TCP]) + T[:3, 3] - T[:3, 2] * arm.m.geom_size[g][1]
        arm.m.geom_quat[g] = _quat(T[:3, :3])
    arm.d.qpos[:7] = q_now
    arm.d.qvel[:] = 0
    mujoco.mj_forward(arm.m, arm.d)
    arm.scan()                                    # what is close or touching already at the start
    start = {k: v[0] for k, v in arm.closest.items()}
    arm.closest.clear()

    pace, simrobot.PACE = simrobot.PACE, False    # as fast as the computer can
    simrobot.reset()
    simrobot._WORLD.update(arm=arm, ink=[])
    robot = simrobot.Robot("sim")
    fa = franka.FrankaArm(robot, robot.load_model(), simrobot.Torques)
    try:
        if cmd == "go_home":
            franka.go_home(fa, threading.Event(), lambda **kv: None, tool_mm=pen_mm, **args)
        elif cmd == "go_pose":
            franka.move_to(fa, threading.Event(), lambda **kv: None, **args)
        else:
            raise ValueError(f"no dry run for {cmd}")
    finally:
        simrobot.PACE = pace
        simrobot.reset()
    robot_s = arm.ticks / 1000.0

    rows = sorted(((p, o, d * 1000.0) for (p, o), (d, _) in arm.closest.items()), key=lambda r: r[2])
    # Touching = closer than 1 mm, except a part that already touched at the start and only moves away from it
    # (e.g. the pad still on the board before going home): that counts if it gets deeper than at the start.
    closer = [r for r in rows if r[2] < start.get((r[0], r[1]), 1.0) * 1000.0 - 1.0]   # closer than at the start
    hits = [r for r in closer if r[2] < 1.0]
    near = [r for r in closer if r[2] < WARN_M * 1000.0 and r not in hits]
    if hits:
        p, o, d = hits[0]
        msg = (f"Dry run: the {p} would hit the {o} on the way. Not moving. Move the arm away from the board "
               "first (jog up), or record a different pose.")
    elif near:
        p, o, d = near[0]
        msg = f"Dry run: safe, but the {p} comes within {d:.0f} mm of the {o}."
    else:
        msg = f"Dry run: safe, every part stays more than {WARN_M * 1000:.0f} mm from the board and the table."
    return dict(ok=not hits, warn=bool(near), message=msg, closest=rows[:5], seconds=time.time() - t0,
                robot_s=robot_s)
