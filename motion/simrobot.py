"""A stand-in for pylibfranka, backed by MuJoCo. The worker uses it when the robot IP is "sim".

Same calls and the same column-major arrays as pylibfranka, so the worker and FrankaArm run unchanged.
It also checks the rules the real robot enforces (read and write alternate, one control at a time,
no read_once during control), paces the 1 kHz loop to the wall clock, leaves ink on the board
and sends camera frames for the UI. Board: flat on a table, see sim.BOARD_CORNER.
"""
import io
import time
import types
import weakref

import mujoco
import numpy as np

from . import sim

PACE = True              # run at real speed; tests switch it off
FRAME_EVERY = 0.2        # s between camera frames
INK_STEP = 0.0015        # m between ink dots
RealtimeConfig = types.SimpleNamespace(kEnforce=0, kIgnore=1)


def board_corners():
    """Pen tip on the sim board's top-left, top-right and bottom-right corners (DrawBot order), m.
    The top edge is the one nearest the robot; "down" points away from it, so z points into the board."""
    (x, y, z), (w, h) = sim.BOARD_CORNER, sim.BOARD_SIZE
    return {"origin": [x, y, z], "xaxis": [x, y + h, z], "yaxis": [x + w, y + h, z]}


class Duration:
    def __init__(self, s): self.s = s
    def to_sec(self): return self.s


class Torques:
    def __init__(self, tau): self.tau, self.motion_finished = tau, False


def _snapshot(arm):
    """A RobotState-like object, laid out like libfranka (column-major arrays)."""
    s = arm.state()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = s["R"], s["pos"]
    f = arm.contact_force() * np.array([0, 0, -1.0])         # like the FR3: the force the robot exerts, downwards
    return types.SimpleNamespace(q=list(s["q"]), dq=list(s["dq"]), O_T_EE=list(T.T.ravel()),
                                 O_F_ext_hat_K=[*f, 0, 0, 0], _J=list(s["J"].T.ravel()), _c=list(s["coriolis"]))


class _Control:
    def __init__(self, robot):
        self.robot, self.reads, self.writes, self.finished = robot, 0, 0, False
        self.t0 = time.perf_counter()

    def readOnce(self):
        if self.reads != self.writes or self.finished:
            raise RuntimeError("readOnce: read and write must alternate")
        self.reads += 1
        if PACE:
            ahead = (self.reads - 1) * 0.001 - (time.perf_counter() - self.t0)
            if ahead > 0.002:
                time.sleep(ahead)
        self.robot._frame()
        return _snapshot(self.robot.arm), Duration(0.0 if self.reads == 1 else 0.001)

    def writeOnce(self, cmd):
        if self.writes != self.reads - 1:
            raise RuntimeError("writeOnce without readOnce")
        self.writes += 1
        tau = np.asarray(cmd.tau, float)
        if not np.all(np.isfinite(tau)):
            raise RuntimeError("torque command is not finite")
        self.robot.arm.step(tau)
        self.robot._ink()
        self.finished = cmd.motion_finished


_WORLD = {}            # one simulated arm per program, like the one real robot behind every connection


def reset():
    """Start the next connection with a fresh simulated arm (tests)."""
    _WORLD.clear()


class Robot:
    def __init__(self, ip, realtime=None):
        if not _WORLD:
            arm = sim.SimArm(sim.build_model(tool="pen"))
            arm.set_pen(sim.HAND_TCP)
            _WORLD.update(arm=arm, ink=[])
        self.arm, self.ink = _WORLD["arm"], _WORLD["ink"]
        self._ctrl, self.on_frame = lambda: None, None     # weak: dropping the control ends it, like libfranka
        self._renderer, self._last_frame = None, 0.0

    def _idle(self):
        ctrl = self._ctrl()
        if ctrl is not None and not ctrl.finished:
            raise RuntimeError("not allowed while a control is running")

    def set_collision_behavior(self, *a): pass
    def automatic_error_recovery(self): pass

    def set_EE(self, NE_T_EE):
        self._idle()
        T = np.array(NE_T_EE, float).reshape(4, 4).T                      # column-major, like libfranka
        if np.allclose(T[:3, :3], np.eye(3)):
            self.arm.set_pen(sim.HAND_TCP + T[2, 3])
        else:
            self.arm.set_eraser(T)

    def load_model(self):
        return types.SimpleNamespace(coriolis=lambda s: s._c, zero_jacobian=lambda s: s._J)

    def read_once(self):
        self._idle()
        self._frame()
        return _snapshot(self.arm)

    def start_torque_control(self):
        self._idle()
        ctrl = _Control(self)
        self._ctrl = weakref.ref(ctrl)
        return ctrl

    def _ink(self):
        if self.arm.contact_force() > 0.3:
            p = self.arm.state()["pos"]
            if self.arm.pad != self.arm.pen:          # the erase end: wipe the ink under the pad
                self.ink[:] = [q for q in self.ink if np.linalg.norm((q - p)[:2]) > sim.ERASER_RADIUS]
                return
            if not self.ink or np.linalg.norm(p - self.ink[-1]) > INK_STEP:
                self.ink.append(p)

    def _frame(self):
        """A JPEG of the scene to on_frame, every FRAME_EVERY seconds."""
        now = time.perf_counter()
        if self.on_frame is None or now - self._last_frame < FRAME_EVERY:
            return
        self._last_frame = now
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.arm.m, 420, 560)
            self.cam = mujoco.MjvCamera()
            self.cam.lookat[:] = [0.5, 0.0, 0.2]
            self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.35, 200, -42
        r = self._renderer
        r.update_scene(self.arm.d, self.cam)
        sc = r.scene
        for p in self.ink[-(sc.maxgeom - sc.ngeom):]:
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, [0.0025, 0.0003, 0],
                                [p[0], p[1], sim.BOARD_CORNER[2] + 0.0003], np.eye(3).ravel(), [0.05, 0.05, 0.05, 1])
            sc.ngeom += 1
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(r.render()).save(buf, "JPEG", quality=80)
        self.on_frame(buf.getvalue())


class Gripper:
    """Closes on a 10 mm pen (PEN_D = 0: nothing in the hand). Like the real hand, it starts un-homed."""
    PEN_D = 0.010

    def __init__(self, ip): self.width, self.grasped, self.max_width = 0.0, False, 0.0

    def read_once(self):
        return types.SimpleNamespace(width=self.width, is_grasped=self.grasped, max_width=self.max_width)

    def homing(self):
        self.width = self.max_width = 0.08
        self.grasped = False
        return True

    def move(self, width, speed):
        self.width, self.grasped = width, False
        return True

    def grasp(self, width, speed, force, eps_in, eps_out):
        self.width = self.PEN_D                       # the fingers stop on the pen, or close fully
        self.grasped = width - eps_in <= self.width <= width + eps_out
        return self.grasped
