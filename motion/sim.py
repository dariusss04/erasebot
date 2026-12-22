"""MuJoCo stand-in for the real FR3: same controller function, simulated arm, board and eraser.

Made to behave like the FCI torque interface: gravity compensated, joint friction compensated,
commands are joint torques at 1 kHz. Board lies flat on a table in front of the robot.
"""
from pathlib import Path

import mujoco
import numpy as np

from . import follow, trajectory

FR3_XML = Path(__file__).resolve().parents[1] / "assets/menagerie/franka_fr3/scene.xml"
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, 0.0])
ERASER_HALF = (0.025, 0.05, 0.02)            # m: 5 cm along the lane, 10 cm across it, 4 cm thick
BOARD_CORNER = (0.35, -0.25, 0.10)           # m, base frame: board corner, top surface height
BOARD_SIZE = (0.40, 0.50)                    # m


def board_pose():
    T = np.eye(4)
    T[:3, 3] = BOARD_CORNER
    return T


PEN_RADIUS = 0.005
ERASER_RADIUS = 0.02                         # m, the round pad on the tool's erase end
HAND_TCP = 0.1034                            # m, flange to the Franka Hand's TCP (between the fingertips)


def build_model(xml=FR3_XML, tool="eraser"):
    """tool "eraser": a 5 x 10 cm pad on the flange. tool "pen": a capsule from the flange, its tip is the TCP
    (length set by SimArm.set_pen, like set_EE on the robot)."""
    spec = mujoco.MjSpec.from_file(str(xml))
    flange = spec.body("fr3_link7").add_body(name="tool_body", pos=[0, 0, 0.107])
    if tool == "pen":
        L = HAND_TCP + 0.1
        flange.add_geom(name="tool", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[PEN_RADIUS, L / 2, 0],
                        pos=[0, 0, L / 2], mass=0.05, friction=[0.4, 0.005, 0.0001], rgba=[0.15, 0.15, 0.15, 1])
        flange.add_site(name="tcp", pos=[0, 0, L + PEN_RADIUS])
        # The tool's erase end: a pad that SimArm.set_eraser places and switches on; until then it collides with nothing.
        flange.add_geom(name="eraser", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ERASER_RADIUS, 0.005, 0],
                        mass=0.02, contype=0, conaffinity=0, friction=[0.4, 0.005, 0.0001], rgba=[0.2, 0.3, 0.8, 0])
    else:
        flange.add_geom(name="tool", type=mujoco.mjtGeom.mjGEOM_BOX, size=ERASER_HALF,
                        pos=[0, 0, ERASER_HALF[2]], mass=0.3, friction=[0.4, 0.005, 0.0001], rgba=[0.2, 0.3, 0.8, 1])
        flange.add_site(name="tcp", pos=[0, 0, 2 * ERASER_HALF[2]])
    (bx, by, bz), (w, h) = BOARD_CORNER, BOARD_SIZE
    spec.worldbody.add_geom(name="board", type=mujoco.mjtGeom.mjGEOM_BOX, size=[w / 2, h / 2, bz / 2],
                            pos=[bx + w / 2, by + h / 2, bz / 2], friction=[0.4, 0.005, 0.0001],
                            rgba=[0.95, 0.95, 0.95, 1])   # MuJoCo uses the larger friction of the two geoms
    for body in spec.bodies:                      # before compile: MuJoCo ignores gravcomp set on a compiled model
        body.gravcomp = 1
    model = spec.compile()
    model.opt.timestep = 0.001
    # set_pen / set_eraser move tool geoms after compiling; the midphase's bounding boxes would still be the old ones.
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE
    # Torque interface like the FCI: actuators become plain motors, gravity and joint friction are compensated.
    model.actuator_gainprm[:, 0] = 1
    model.actuator_biasprm[:] = 0
    model.actuator_ctrlrange[:] = model.actuator_forcerange
    model.dof_frictionloss[:] = 0
    return model


class SimArm:
    def __init__(self, model=None):
        self.m = model or build_model()
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:7] = HOME
        mujoco.mj_forward(self.m, self.d)
        self.tcp = self.m.site("tcp").id
        self.pad, self.board = self.m.geom("tool").id, self.m.geom("board").id
        self.pen = self.pad
        self._J = np.zeros((6, self.m.nv))

    def set_pen(self, length):
        """Pen tip `length` m beyond the flange: resizes the capsule and moves the TCP site."""
        g = self.pad = self.pen
        body_len = length - PEN_RADIUS                # the capsule's round end reaches the tip
        self.m.geom_size[g][1] = body_len / 2
        self.m.geom_pos[g] = [0, 0, body_len / 2]
        self.m.geom_rbound[g] = body_len / 2 + PEN_RADIUS
        self.m.site_pos[self.tcp] = [0, 0, length]
        self.m.site_quat[self.tcp] = [1, 0, 0, 0]
        self._eraser(False)
        mujoco.mj_forward(self.m, self.d)

    def set_eraser(self, T):
        """The erase end is the TCP: T = eraser face pose in the Hand TCP frame (4x4, z out of the face).
        The pen stays in the hand and still collides."""
        pos = np.array([0, 0, HAND_TCP]) + T[:3, 3]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, T[:3, :3].ravel())
        g = self.pad = self._eraser(True)
        # Compiled at the body origin, both are flagged "same frame as the body" and their pos/quat would be ignored.
        self.m.geom_sameframe[g] = self.m.site_sameframe[self.tcp] = 0
        self.m.geom_pos[g] = pos - T[:3, 2] * self.m.geom_size[g][1]       # pad behind the face
        self.m.geom_quat[g] = quat
        self.m.site_pos[self.tcp], self.m.site_quat[self.tcp] = pos, quat
        mujoco.mj_forward(self.m, self.d)

    def _eraser(self, on):
        g = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "eraser")
        if g >= 0:
            self.m.geom_contype[g] = self.m.geom_conaffinity[g] = int(on)
            self.m.geom_rgba[g][3] = float(on)
        return g

    def state(self):
        """What the real robot gives us every tick: joints, tool pose, Jacobian, Coriolis."""
        d = self.d
        mujoco.mj_jacSite(self.m, d, self._J[:3], self._J[3:], self.tcp)
        return dict(q=d.qpos[:7].copy(), dq=d.qvel[:7].copy(), J=self._J[:, :7].copy(),
                    pos=d.site_xpos[self.tcp].copy(), R=d.site_xmat[self.tcp].reshape(3, 3).copy(),
                    coriolis=(d.qfrc_bias - d.qfrc_gravcomp)[:7].copy())

    def step(self, tau, last=False):
        self.d.ctrl[:7] = tau
        mujoco.mj_step(self.m, self.d)

    def contact_force(self, normal=None):
        """Normal force between eraser and board, N."""
        f, total = np.zeros(6), 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if {c.geom1, c.geom2} == {self.pad, self.board}:
                mujoco.mj_contactForce(self.m, self.d, i, f)
                total += f[0]
        return total


def run(polylines, motion=trajectory.Motion(), k_normal=600.0, arm=None, on_tick=None):
    """Follow a board path in simulation. Returns a log dict of arrays.
    on_tick(i, n, pos, force) is called every tick; return True from it to lift and stop."""
    log = follow.run(arm or SimArm(), polylines, board_pose(), motion, k_normal, q_rest=HOME, on_tick=on_tick)
    # MuJoCo's box-on-box contact flickers while sliding (single-tick impulses); the 20 ms mean is the real force.
    log["force_avg"] = np.convolve(log["force"], np.ones(20) / 20, mode="same")
    return log


def plot(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    T = log["board"]
    to_board = lambda p: (p - T[:3, 3]) @ T[:3, :3]
    act, tgt, c = to_board(log["pos"]), to_board(log["target"]), log["contact"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(tgt[c, 0] * 1000, tgt[c, 1] * 1000, ".", ms=1, color="0.7", label="target (contact)")
    ax[0].plot(act[c, 0] * 1000, act[c, 1] * 1000, ".", ms=1, color="C0", label="eraser")
    ax[0].set(title="Path on the board", xlabel="board x [mm]", ylabel="board y [mm]", aspect="equal")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[1].plot(log["t"], log["force_avg"], color="C3")
    ax[1].set(title="Normal force eraser on board (20 ms mean)", xlabel="t [s]", ylabel="N")
    ax[2].plot(log["t"], act[:, 2] * 1000, label="eraser z")
    ax[2].plot(log["t"], tgt[:, 2] * 1000, "--", label="target z")
    ax[2].set(title="Height above the board", xlabel="t [s]", ylabel="mm")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    import time
    area = trajectory.zigzag(0.08, 0.10, 0.32, 0.40, lane_m=2 * ERASER_HALF[1])
    t0 = time.time()
    log = run([area])
    c = log["contact"]
    print(f"{len(log['t'])} ticks ({log['t'][-1]:.1f} s robot time) in {time.time() - t0:.1f} s; "
          f"contact force mean {log['force'][c].mean():.1f} N (expected 600 N/m x 15 mm = 9 N)")
    out = Path(__file__).resolve().parents[1] / "docs/images/sim-erase.png"
    plot(log, out)
    print("plot:", out)
