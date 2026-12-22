"""FrankaArm and the worker against simrobot (pylibfranka's calls, backed by MuJoCo).
Checks the column-major conversions, tick handling and the command flow, without the robot."""
import multiprocessing as mp
import queue
import threading
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from motion import controller, franka, follow, sim, simrobot, trajectory

simrobot.PACE = False                                   # as fast as the computer can
LINE = [np.array([[0.12, 0.25], [0.28, 0.25]])]
JOB = dict(T_board=sim.board_pose(), polylines=LINE, force=3.0, k_normal=600.0, motion={"v_contact": 0.05})


class Arm(unittest.TestCase):
    def arm(self):
        simrobot.reset()
        r = simrobot.Robot("sim")
        return r, franka.FrankaArm(r, r.load_model(), simrobot.Torques)

    def test_state_matches_the_simulator(self):
        r, arm = self.arm()
        s_fake, s_sim = arm.state(), r.arm.state()
        for k in ("q", "pos", "R", "J", "coriolis"):
            np.testing.assert_allclose(s_fake[k], s_sim[k], atol=1e-12)

    def test_draws_a_line_with_the_asked_force(self):
        r, arm = self.arm()
        m = trajectory.Motion(v_contact=0.05, depth_m=3.0 / 600)
        log = follow.run(arm, LINE, sim.board_pose(), m, 600.0)
        c = log["contact"]
        self.assertIsNone(arm.ctrl)                                         # the session was ended
        r.read_once()                                                       # and the robot is free again
        self.assertAlmostEqual(log["force"][c].mean(), 3.0, delta=0.5)
        err = ((log["pos"] - log["target"]) @ log["board"][:3, :3])[c, :2]
        self.assertLess(np.abs(err).max(), 0.005)
        self.assertGreater(len(r.ink), 50)                                  # the pen left a line

    def test_force_loop_finds_a_board_calibrated_too_high(self):
        T = sim.board_pose()
        T[2, 3] += 0.006                                  # the calibrated plane sits 6 mm above the real board
        m = trajectory.Motion(v_contact=0.05, depth_m=3.0 / 600)
        r, arm = self.arm()
        plain = follow.run(arm, LINE, T, m, 600.0)
        self.assertLess(plain["force"][plain["contact"]].mean(), 0.5)       # 5 mm deep is not enough: no line
        r, arm = self.arm()
        log = follow.run(arm, LINE, T, m, 600.0, force_target=3.0)
        f = log["force"][log["contact"]]
        self.assertAlmostEqual(f.mean(), 3.0, delta=0.7)
        c, k = log["contact"], log["k"]
        moving = np.flatnonzero(c & (k > k[c].min()))                       # after the wait at the stroke's start
        means = log["force"][moving[:len(moving) // 20 * 20]].reshape(-1, 20).mean(axis=1)
        # Pressing from the start: as few empty 20 ms windows as a plain draw on a right board (MuJoCo flickers, ~5 %)
        self.assertLess((means < 0.2).mean(), 0.1)
        self.assertGreater(means[:5].mean(), 1.0)
        self.assertGreater(log["extra"].max(), 0.004)                       # it went about 6 mm deeper
        self.assertLess(log["extra"].max(), 20.0 / 600 - 0.005 + 1e-9)     # never past the force cap

    def test_force_loop_many_short_strokes_with_friction_help(self):
        T = sim.board_pose()
        T[2, 3] += 0.006                                  # calibrated 6 mm too high, as on the lab board
        arc = 0.20 + 0.03 * np.c_[np.cos(np.linspace(0, np.pi, 40)), np.sin(np.linspace(0, np.pi, 40))]
        strokes = [np.array([[0.12, 0.20], [0.16, 0.20]]), np.array([[0.20, 0.30], [0.20, 0.34], [0.24, 0.34]]),
                   arc, np.array([[0.26, 0.22], [0.30, 0.26]])]
        m = trajectory.Motion(v_contact=0.03, depth_m=2.5 / 600)
        r, arm = self.arm()
        log = follow.run(arm, strokes, T, m, 600.0, force_target=2.5, friction_nm=0.5)
        c, k, f = log["contact"], log["k"], log["force"]
        starts = [i for i in range(1, len(k)) if c[i] and not c[i - 1]]
        self.assertEqual(len(starts), 4)
        np.testing.assert_allclose(log["extra"][starts], 0, atol=1e-4)     # every stroke starts without old depth
        moving = np.flatnonzero(c & np.r_[False, k[1:] != k[:-1]])
        means = f[moving[:len(moving) // 20 * 20]].reshape(-1, 20).mean(axis=1)
        self.assertAlmostEqual(means.mean(), 2.5, delta=0.6)
        self.assertLess((means < 0.2).mean(), 0.1)                          # touching on every stroke
        self.assertLess(means.max(), 8.0)                                   # no slam
        T0 = log["board"]
        err = ((log["pos"] - log["target"]) @ T0[:3, :3])[c, :2]
        self.assertLess(np.abs(err).max(), 0.006)                           # the friction help does not push it off

    def test_teach_eraser_on_a_point_recovers_all_four_numbers(self):
        T_e = franka.eraser_pose(58, -12, 104, 177)
        R = Rotation.from_euler("xyz", [170, 20, 35], degrees=True).as_matrix()
        hand = np.array([0.5, 0.1, 0.3])
        face = hand + R @ T_e[:3, 3]
        T_board = np.eye(4)
        T_board[:3, 2] = -R @ T_e[:3, 2]
        T_board[:3, 0] = np.cross([0, 1, 0], T_board[:3, 2]) / np.linalg.norm(np.cross([0, 1, 0], T_board[:3, 2]))
        T_board[:3, 1] = np.cross(T_board[:3, 2], T_board[:3, 0])
        T_board[:3, 3] = face + 0.2 * T_board[:3, 0]
        pen = hand + R[:, 2] * 0.13
        np.testing.assert_allclose(franka.teach_eraser(R, pen, T_board, 130, face), (58, -12, 104, 177), atol=1e-9)

    def test_erase_from_the_current_pose_keeps_its_angle(self):
        r, arm = self.arm()
        s0 = arm.state()
        area = trajectory.zigzag(0.08, 0.10, 0.20, 0.18, 0.04, 0.3, there_and_back=True)
        log = follow.run(arm, [area], sim.board_pose(), trajectory.Motion(v_contact=0.05, depth_m=3.0 / 600), 600.0,
                         approach=False)
        np.testing.assert_allclose(log["target"][0], s0["pos"], atol=1e-9)    # starts where the tool is: no detour
        self.assertGreater(log["force"][log["contact"]].mean(), 1.5)          # and still erases with force

    def test_erase_from_a_tilted_pose_lays_the_tool_flat(self):
        r, arm = self.arm()
        tilt = Rotation.from_euler("y", 6, degrees=True).as_matrix()
        mujoco.mj_forward(r.arm.m, r.arm.d)
        log = follow.run(arm, [trajectory.zigzag(0.08, 0.10, 0.20, 0.18, 0.04, 0.3, there_and_back=True)],
                         sim.board_pose() @ np.block([[tilt, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]),
                         trajectory.Motion(v_contact=0.05, depth_m=3.0 / 600), 600.0, approach=False)
        R_end = Rotation.from_matrix(r.arm.state()["R"])
        tool_z = R_end.as_matrix()[:, 2]
        board_z = (sim.board_pose()[:3, :3] @ tilt)[:, 2]
        self.assertLess(np.degrees(np.arccos(np.clip(-tool_z @ board_z, -1, 1))), 2.0)   # flat on the (tilted) board

    def test_speeds_above_the_app_maximum_are_refused(self):
        stop = threading.Event()
        for call in (lambda: franka.jog(None, np.zeros(3), stop, print, v=1.0),
                     lambda: franka.go_home(None, stop, print, v=1.0),
                     lambda: franka.move_to(None, stop, print, pos=[0.4, 0.0, 0.3], turn_speed=2.0),
                     lambda: franka.draw(None, {"force": 2.5, "k_normal": 600, "polylines": [], "T_board": np.eye(4),
                                                "motion": {"v_contact": 1.0}}, stop, print)):
            with self.assertRaises(ValueError):
                call()

    def test_go_home_from_low_never_goes_lower(self):
        r, arm = self.arm()
        r.arm.d.qpos[:7] = sim.HOME + [0.0, 0.8, 0.0, 0.7, 0.0, 0.2, 0.0]   # tool 34 cm high, home is at 49 cm
        mujoco.mj_forward(r.arm.m, r.arm.d)
        heights = []
        franka.go_home(arm, threading.Event(), lambda **kv: heights.append(kv["pos"][2]), v=0.3, lift_v=0.05)
        self.assertGreater(min(heights), heights[0] - 0.003)                # up first: never below where it began
        np.testing.assert_allclose(r.arm.state()["q"], franka.Q_HOME, atol=0.04)

    def test_tool_position_matches_the_robot(self):
        r, arm = self.arm()
        np.testing.assert_allclose(franka.tool_position(r.arm.state()["q"]), arm.state()["pos"], atol=0.002)

    def test_torque_reference_is_zero_then_the_applied_torque(self):
        r, arm = self.arm()
        arm.start()
        self.assertTrue(np.all(arm.state()["tau_d"] == 0))                   # the FR3 wants 0 first
        arm.step(np.full(7, 0.1))
        np.testing.assert_allclose(arm.state()["tau_d"], 0.1)               # then what it received
        arm.step(np.zeros(7), last=True)

    def test_free_drive_brakes_harder_when_fast_and_pushes_back_at_limits(self):
        mid = (franka.Q_MIN + franka.Q_MAX) / 2
        slow, fast = franka.free_torque(mid, np.full(7, 0.1)), franka.free_torque(mid, np.full(7, 0.5))
        self.assertTrue(np.all(slow < 0))
        np.testing.assert_allclose((fast / 0.5) / (slow / 0.1), 1.25 / 1.01)              # damping grows with speed
        swing = franka.free_torque(mid, np.full(7, 3.0))
        self.assertTrue(np.all(np.abs(swing) <= franka.TAU_MAX / 2 + 1e-9))               # never past half the limit
        near_max = franka.Q_MAX - 0.05
        self.assertTrue(np.all(franka.free_torque(near_max, np.zeros(7)) < 0))           # pushed back down
        self.assertTrue(np.all(franka.free_torque(franka.Q_MIN + 0.05, np.zeros(7)) > 0))
        np.testing.assert_allclose(franka.free_torque(mid, np.zeros(7)), 0)               # free in between

    def test_error_names_the_joint_nearest_its_limit(self):
        q = (franka.Q_MIN + franka.Q_MAX) / 2
        q[2] = franka.Q_MAX[2] - np.radians(0.2)
        text = franka.diagnose("draw", 'Move command aborted: motion aborted by reflex! ["joint_velocity_violation"]', q)
        self.assertTrue(text.startswith("**draw stopped: joint_velocity_violation**"))
        self.assertIn("joint 3 closest to its limit, 0° left: **too close, a pose problem**", text)
        self.assertIn("Timing:", franka.diagnose("jog", "network down"))   # without joints: timing still there

    def test_realtime_priority_never_raises(self):
        note = franka.realtime_priority()                                  # on a Mac: says what did not work
        self.assertIn("core", note)
        self.assertIn("priority", note)

    def test_pen_transform_is_column_major(self):
        self.assertAlmostEqual(franka.pen_transform(120)[14], 0.12)

    def test_eraser_pose_and_pen_clearance(self):
        T = franka.eraser_pose(60, 55, 65, 90)
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.degrees(np.arccos(T[2, 2])), 60)          # tilted 60 deg from the pen axis
        self.assertGreater(T[1, 2], 0)                                       # towards the Hand's y (around 90)
        np.testing.assert_allclose(T[:3, 3], [0, 0.065, 0.055], atol=1e-12)
        # Flat on the board, the board plane passes through the face centre with normal z_e.
        self.assertAlmostEqual(franka.pen_clearance_mm(T, 150), 65 * np.sin(np.radians(60)) - 95 * 0.5)
        self.assertLess(franka.pen_clearance_mm(franka.eraser_pose(45, 55, 65, 0), 150), 0)   # pen would hit

    def test_measure_eraser_recovers_the_pose(self):
        T_e = franka.eraser_pose(58, 47, 70, -120)
        R = Rotation.from_euler("xyz", [170, 20, 35], degrees=True).as_matrix()
        hand = np.array([0.5, 0.1, 0.3])
        face = hand + R @ T_e[:3, 3]
        T_board = np.eye(4)                               # board through the face, normal against the eraser axis
        T_board[:3, 2] = -R @ T_e[:3, 2]
        T_board[:3, 0] = np.cross([0, 1, 0], T_board[:3, 2]) / np.linalg.norm(np.cross([0, 1, 0], T_board[:3, 2]))
        T_board[:3, 1] = np.cross(T_board[:3, 2], T_board[:3, 0])
        T_board[:3, 3] = face + 0.2 * T_board[:3, 0]      # the origin is anywhere on the plane
        pen = hand + R[:, 2] * 0.15
        np.testing.assert_allclose(franka.measure_eraser(R, pen, T_board, 150, 70), (58, 47, -120), atol=1e-9)


class Worker(unittest.TestCase):
    def setUp(self):
        simrobot.reset()
        self.cmds, self.out, self.stop = queue.Queue(), queue.Queue(), threading.Event()
        self.t = threading.Thread(target=franka.worker, args=("sim", self.cmds, self.out, self.stop), daemon=True)
        self.t.start()
        self.assertEqual(self.wait_for("connected")["connected"], "sim")

    def tearDown(self):
        self.cmds.put(("quit", None))
        self.t.join(timeout=10)
        self.assertFalse(self.t.is_alive())

    def wait_for(self, key, value=None, timeout=60):
        while True:
            msg = self.out.get(timeout=timeout)
            if key in msg and (value is None or msg[key] == value):
                return msg

    def pos(self):
        """A fresh idle position report."""
        while not self.out.empty():
            self.out.get()
        return np.array(self.wait_for("pos")["pos"])

    def test_pen_length_moves_the_tip(self):
        before = self.pos()
        self.cmds.put(("pen", 120.0))
        self.wait_for("pen_mm")
        self.assertAlmostEqual(before[2] - self.pos()[2], 0.12, places=6)  # tool points down

    def test_jog_moves_the_tip(self):
        start = self.pos()
        self.cmds.put(("jog", {"delta": [0.0, 0.03, -0.02]}))
        self.wait_for("mode", "moving")
        self.wait_for("mode", "idle")
        np.testing.assert_allclose(self.pos() - start, [0.0, 0.03, -0.02], atol=0.002)

    def test_jog_too_far_is_refused(self):
        self.cmds.put(("jog", {"delta": [0.5, 0.0, 0.0]}))
        self.assertIn("longer than", self.wait_for("mode", "error")["error"])

    def test_draw_then_free_drive(self):
        self.cmds.put(("draw", JOB))
        done = self.wait_for("done")["done"]
        self.assertFalse(done["stopped"])
        self.assertAlmostEqual(done["mean_force"], 3.0, delta=0.5)
        x0, y0, x1, y1 = done["drawn_mm"]                                   # the line as really drawn, board mm
        self.assertAlmostEqual(x0, 120, delta=3); self.assertAlmostEqual(x1, 280, delta=3)
        self.assertAlmostEqual(y0, -250, delta=3); self.assertAlmostEqual(y1, -250, delta=3)
        self.assertEqual(done["lost"], 0)                                  # timing is reported with every run
        self.assertGreater(done["worst_ms"], 0)
        h = done["height"]                                                 # flat sim board: tip on the surface
        self.assertAlmostEqual(h["target"], -5.0)
        self.assertTrue(-2.0 < h["min"] <= h["max"] < 1.0, h)
        self.assertLess(h["tilt_deg"], 3.0)
        self.cmds.put(("free_drive", None))
        self.wait_for("mode", "free drive")
        self.stop.set()
        self.wait_for("mode", "idle")

    def test_erase_with_the_tilted_end_wipes_the_drawing(self):
        self.cmds.put(("pen", 100.0))
        self.cmds.put(("draw", JOB))
        self.wait_for("done")
        ink = len(simrobot._WORLD["ink"])
        self.assertGreater(ink, 50)
        ee = franka.eraser_pose(60, 40, 80, 0)
        area = trajectory.zigzag(0.10, 0.22, 0.30, 0.28, lane_m=0.04, overlap=0.3)
        self.cmds.put(("draw", {**JOB, "polylines": [area], "force": 5.0, "ee": ee.tolist(), "mode": "erasing"}))
        self.wait_for("mode", "erasing")
        done = self.wait_for("done")["done"]
        self.assertFalse(done["stopped"])
        self.assertAlmostEqual(done["mean_force"], 5.0, delta=1.0)
        self.assertLess(len(simrobot._WORLD["ink"]), ink * 0.05)          # nearly all of the line is gone
        self.wait_for("mode", "idle")                                      # the session is closed, pen set back
        np.testing.assert_allclose(simrobot._WORLD["arm"].m.site_pos[simrobot._WORLD["arm"].tcp],
                                   [0, 0, sim.HAND_TCP + 0.1])             # the pen is the tool again

    def test_go_home_untwists_the_joints(self):
        self.wait_for("pos")                                               # the worker made the simulated arm
        arm = simrobot._WORLD["arm"]
        arm.d.qpos[:7] = sim.HOME + [-1.2, 0.2, 1.4, 0.3, 0.6, -0.2, -1.0]  # wound up: joints 1 and 3 twisted apart
        arm.d.qvel[:] = 0
        z0 = arm.state()["pos"][2]
        self.cmds.put(("go_home", {"v": 0.3, "lift_v": 0.05}))
        top = z0
        while (msg := self.wait_for("mode")).get("mode") == "moving":
            top = max(top, msg.get("pos", [0, 0, top])[2])
        self.assertEqual(msg["mode"], "idle")
        self.assertGreater(top - z0, 0.09)                                 # lifted first
        np.testing.assert_allclose(arm.state()["q"], franka.Q_HOME, atol=0.03)

    def test_go_home_with_own_joint_stiffness(self):
        self.wait_for("pos")
        arm = simrobot._WORLD["arm"]
        arm.d.qpos[:7] = sim.HOME + [-0.6, 0.1, 0.5, 0.2, 0.3, -0.1, -0.5]
        arm.d.qvel[:] = 0
        self.cmds.put(("go_home", {"v": 0.3, "lift_v": 0.05, "k_joint": [400, 400, 400, 400, 200, 100, 40]}))
        while self.wait_for("mode").get("mode") == "moving":
            pass
        np.testing.assert_allclose(arm.state()["q"], franka.Q_HOME, atol=0.04)

    def test_joint_gains_are_checked_and_damped_like_libfranka(self):
        k, d = franka.joint_gains(franka.K_JOINT, franka.MAX_K_JOINT, "x")
        np.testing.assert_allclose(d, franka.D_JOINT, atol=2.0)            # 2 sqrt(k) ~ libfranka's example damping
        with self.assertRaises(ValueError):
            franka.joint_gains([10] * 6, franka.MAX_K_NULL, "x")           # needs 7
        with self.assertRaises(ValueError):
            franka.joint_gains([10] * 6 + [500], franka.MAX_K_NULL, "x")   # one too stiff

    def test_go_to_a_recorded_pose(self):
        self.wait_for("pos")
        target = (franka.Q_HOME + np.array([0.3, 0.2, -0.2, 0.3, 0.1, -0.2, 0.3])).tolist()
        self.cmds.put(("go_home", {"v": 0.3, "lift_v": 0.05, "q_target": target}))
        while self.wait_for("mode").get("mode") == "moving":
            pass
        np.testing.assert_allclose(simrobot._WORLD["arm"].state()["q"], target, atol=0.04)
        self.cmds.put(("go_home", {"q_target": [0.0] * 7}))                # joint 4 at 0: past its limit, refused
        self.assertIn("outside the FR3's limits", self.wait_for("error")["error"])

    def test_move_to_a_pose_near_the_board_never_dips_below_it(self):
        self.wait_for("pos")
        arm = simrobot._WORLD["arm"]
        R = Rotation.from_euler("y", 30, degrees=True).as_matrix() @ arm.state()["R"]
        target = np.array([0.50, 0.05, sim.BOARD_CORNER[2] + 0.025])        # 2.5 cm above the board, tilted 30 deg
        lowest = arm.state()["pos"][2]
        self.cmds.put(("go_pose", {"pos": target.tolist(), "R": R.tolist(), "v": 0.1, "turn_speed": 0.5}))
        while (msg := self.wait_for("mode")).get("mode") == "moving":
            lowest = min(lowest, msg.get("pos", [0, 0, lowest])[2])
        self.assertEqual(msg["mode"], "idle")
        self.assertGreater(lowest, target[2] - 0.005)                      # never lower than the target
        s = arm.state()
        self.assertLess(np.linalg.norm(s["pos"] - target), 0.005)
        self.assertLess(np.degrees(np.linalg.norm(controller.orientation_error(R, s["R"]))), 2.0)

    def test_session_status_goes_through_shared_memory(self):
        live = mp.get_context("spawn").RawArray("d", franka.LIVE_SIZE)
        cmds, out = queue.Queue(), queue.Queue()                            # its own worker, not the setUp one
        t = threading.Thread(target=franka.worker, args=("sim", cmds, out, threading.Event(), True, False, live),
                             daemon=True)
        t.start()
        while "connected" not in out.get(timeout=60):
            pass
        cmds.put(("draw", JOB))
        while "done" not in (msg := out.get(timeout=60)):
            self.assertNotIn(msg.get("mode"), ("drawing", "moving"))         # nothing of the session on the queue
        seq, kv = franka.live_read(live)
        self.assertGreater(seq, 0)
        self.assertEqual(kv["mode"], "drawing")
        self.assertEqual(len(kv["q"]), 7)
        cmds.put(("quit", None))
        t.join(timeout=10)

    def test_air_test_never_touches(self):
        ee = franka.eraser_pose(60, 40, 80, 0).tolist()
        area = trajectory.zigzag(0.10, 0.22, 0.30, 0.28, lane_m=0.04)
        self.cmds.put(("draw", {**JOB, "polylines": [area], "ee": ee, "mode": "erasing", "air_m": 0.02}))
        self.assertAlmostEqual(self.wait_for("done")["done"]["mean_force"], 0.0, delta=0.1)   # lanes run, no force
        self.assertEqual(simrobot._WORLD["arm"].contact_force(), 0.0)

    def test_stop_lifts_the_pen(self):
        self.cmds.put(("draw", JOB))
        while self.wait_for("mode", "drawing").get("progress", 0) < 0.5:   # stop in the middle, pen on the board
            pass
        self.stop.set()
        self.assertTrue(self.wait_for("done")["done"]["stopped"])
        self.assertGreater(self.pos()[2] - sim.BOARD_CORNER[2], 0.03)       # lifted off the board

    def test_open_and_grasp(self):
        self.cmds.put(("open", None))                                      # not homed yet: refused, says why
        self.assertIn("Home gripper", self.wait_for("error")["error"])
        self.cmds.put(("home", None))
        self.assertAlmostEqual(self.wait_for("gripper")["gripper"]["width_mm"], 80.0)
        self.cmds.put(("open", None))
        self.assertAlmostEqual(self.wait_for("gripper")["gripper"]["width_mm"], 75.0)    # 5 mm short of the stop
        simrobot.Gripper.PEN_D = 0.0                                       # nothing in the hand: says so
        try:
            self.cmds.put(("grasp", None))
            self.assertIn("closed on nothing", self.wait_for("error")["error"])
        finally:
            simrobot.Gripper.PEN_D = 0.010
        self.cmds.put(("open", None))
        self.wait_for("gripper")
        self.cmds.put(("grasp", None))                                     # any pen width is held
        msg = self.wait_for("gripper")
        self.assertTrue(msg["gripper"]["grasped"])
        self.assertAlmostEqual(msg["gripper"]["width_mm"], 10.0)
        self.assertNotIn("error", msg)


class Client(unittest.TestCase):
    """The UI side with real processes: one torque session per worker process, then a fresh worker."""

    def wait(self, client, cond, timeout=60):
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            if cond(client.poll()):
                return client.status
            time.sleep(0.05)
        self.fail(f"timed out, status {client.status}")

    def test_new_process_after_each_session(self):
        c = franka.FrankaClient()
        try:
            c.connect("sim", one_session=True)
            self.wait(c, lambda s: s.get("connected") == "sim" and s.get("pos"))
            c.send("pen", 100.0)
            first = c.proc
            c.send("jog", {"delta": [0, 0, -0.01]})
            self.wait(c, lambda s: c.proc is not first and c.alive() and s.get("mode") == "idle")   # respawned
            second = c.proc
            c.send("jog", {"delta": [0, 0, -0.01]})                                                  # works again
            self.wait(c, lambda s: c.proc is not second and c.alive() and s.get("mode") == "idle")
            self.assertEqual(c.pen, 100.0)
            self.assertNotIn("error", c.status)
        finally:
            c.close()


class Corners(unittest.TestCase):
    def test_square_stops_at_its_corners_and_an_arc_does_not(self):
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], float)
        self.assertEqual(len(trajectory.split_at_corners(sq, 30)), 4)
        a = np.linspace(0, np.pi, 200)
        arc = np.column_stack([np.cos(a), np.sin(a)]) * 0.05
        self.assertEqual(len(trajectory.split_at_corners(arc, 30)), 1)
        m = trajectory.Motion()
        t, _, contact = trajectory.build([arc], m)
        length = np.pi * 0.05
        self.assertLess(contact.sum() * m.dt, length / m.v_contact + m.v_contact / m.accel + 0.01)   # one trapezoid

    def test_tool_turns_as_little_as_possible(self):
        T = sim.board_pose()
        a = 0.4
        R_now = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ np.diag([1, -1, -1])
        R = trajectory.tool_rotation(T, R_now)
        np.testing.assert_allclose(R, R_now, atol=1e-12)                     # already on the normal: no turn
        np.testing.assert_allclose(R[:, 2], -T[:3, 2])

    def test_sim_corners_give_the_sim_board(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from drawing import board
        c = simrobot.board_corners()
        T = board.to_robot(board.frame_from_3_points(*[[v * 1000 for v in c[k]] for k in board.POINTS]))
        np.testing.assert_allclose(T[:3, 2], [0, 0, 1], atol=1e-12)        # z out of the board = up
        np.testing.assert_allclose(T[:3, 3], sim.BOARD_CORNER, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
