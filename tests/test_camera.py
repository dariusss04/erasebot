"""Camera integration (drawing/camera.py) and the erase-check loop (drawing/erase_loop.py). Run from the repository root.
The camera parts use the camera team's synthetic images, so no camera is needed."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drawing import board, camera as cam                       # noqa: E402
from drawing.erase_loop import MAX_ROUNDS, EraseLoop           # noqa: E402


def sim_camera(tmp):
    """Camera on the simulated board with a clean-board photo in a temporary folder."""
    cam.REFERENCE = {"real": Path(tmp) / "ref.png", "sim": Path(tmp) / "ref_sim.png"}
    c = cam.Camera("sim")
    ok, msg = c.save_reference(cam.sim_photo(c.cfg, []))
    assert ok, msg
    return c


class Boxes(unittest.TestCase):
    def test_specks_under_3_by_3_mm_are_dropped_thin_lines_stay(self):
        kept, dropped = cam.drop_small_boxes([(10, 10, 12, 12), (10, 10, 11, 60), (0, 0, 2.9, 2.9), (0, 0, 3, 1)])
        self.assertEqual(kept, [[10, 10, 11, 60], [0, 0, 3, 1]])
        self.assertEqual(dropped, [[10, 10, 12, 12], [0, 0, 2.9, 2.9]])

    def test_touch_size_of_the_lab_marker_layout(self):
        w, h = cam.marker_touch_size(cam.Camera("real").cfg)
        self.assertAlmostEqual(w, 545.6, delta=0.5)            # marker 0 -> 1 top-left corners, ruler 545 mm
        self.assertAlmostEqual(h, 442.5, delta=1.0)


class Frames(unittest.TestCase):
    def test_board_touched_at_the_marker_corners_matches(self):
        cfg = cam.Camera("real").cfg
        self.assertIsNone(cam.frame_mismatch(cfg, 546, 443))

    def test_board_touched_elsewhere_is_refused(self):
        cfg = cam.Camera("real").cfg                           # the lab case: a 452 x 425 mm board was loaded
        self.assertIn("marker corners", cam.frame_mismatch(cfg, 452, 425))

    def test_whole_board_region_is_the_camera_area_inside_the_board(self):
        cfg = cam.Camera("real").cfg
        self.assertEqual(cam.check_region(cfg, 546, 443), (20.0, 65.0, 546, 405.0))
        self.assertEqual(cam.check_region(cfg, 546, 443, area=(125, 120, 325, 302)), (125, 120, 325, 302))

    def test_camera_boxes_are_cut_to_the_board(self):
        self.assertEqual(cam.clip_box((500, -10, 580, 60), 546, 443), (500, 0.0, 546, 60))


class MeasuredLayout(unittest.TestCase):
    """The lab case of 2026-12-03: markers re-taped, board.yaml still has the old ruler positions, the touch at the
    marker corners gives 453 x 411 mm. Measuring the layout from the touch must make camera and robot agree."""

    def test_layout_from_the_touch_and_a_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam.MEASURED_MARKERS = Path(tmp) / "markers.json"
            cam.REFERENCE = {"real": Path(tmp) / "ref.png", "sim": Path(tmp) / "ref_sim.png"}
            c = cam.Camera("real")
            true_tl = {0: (0.0, 0.0), 1: (453.0, 0.0), 2: (455.0, 411.0), 3: (3.0, 404.0)}
            truth = cam.config_with_markers(c.cfg, 35.0, true_tl)
            touch = [[400.0, 200.0, 50.0], [400.0, -253.0, 50.0], [-11.0, -255.0, 50.0]]   # robot mm, same layout
            self.assertIsNotNone(cam.frame_mismatch(c.cfg, 453, 411))       # board.yaml: the old layout
            ok, msg = c.measure_markers(cam.sim_photo(truth, []), touch)
            self.assertTrue(ok, msg)
            self.assertIsNone(cam.frame_mismatch(c.cfg, 453, 411))          # camera frame = robot frame now
            self.assertAlmostEqual(c.cfg.marker_size_mm, 35.0, delta=0.5)
            x3, y3 = (v - 17.5 for v in c.cfg.marker_centers_mm[3])
            self.assertAlmostEqual(x3, 3.0, delta=1.5)
            self.assertAlmostEqual(y3, 404.0, delta=1.5)
            self.assertTrue(cam.MEASURED_MARKERS.exists())
            again = cam.Camera("real").cfg.marker_centers_mm                    # kept on restart (rounded to 0.1)
            for i in range(4):
                np.testing.assert_allclose(again[i], c.cfg.marker_centers_mm[i], atol=0.1)
            # ink is found where the robot thinks it is
            c.save_reference(cam.sim_photo(truth, []))
            ink = np.column_stack([np.linspace(300, 360, 40), np.full(40, 250.0)])
            r = c.check(cam.sim_photo(truth, ink), roi=cam.check_region(c.cfg, 453, 411))
            self.assertTrue(r["ok"], r["message"])
            (b,) = r["boxes"]
            self.assertTrue(abs(b[0] - 300) < 4 and abs(b[2] - 360) < 4 and b[1] < 250 < b[3], b)

    def test_wrong_corner_touched_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            cam.MEASURED_MARKERS = Path(tmp) / "markers.json"
            c = cam.Camera("real")
            truth = cam.config_with_markers(c.cfg, 35.0, {0: (0, 0), 1: (453, 0), 2: (455, 411), 3: (3, 404)})
            touch = [[400.0, 200.0, 50.0], [400.0, -253.0, 50.0], [300.0, -255.0, 50.0]]   # third point 311 mm off
            ok, msg = c.measure_markers(cam.sim_photo(truth, []), touch)
            self.assertFalse(ok)
            self.assertFalse(cam.MEASURED_MARKERS.exists())


class SimPhoto(unittest.TestCase):
    def test_two_marks_give_two_boxes_and_a_speck_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = sim_camera(tmp)
            line_a = np.column_stack([np.linspace(60, 110, 35), np.full(35, 100.0)])
            line_b = np.column_stack([np.full(30, 400.0), np.linspace(280, 320, 30)])
            speck = np.array([[250.0, 200.0]])
            r = c.check(cam.sim_photo(c.cfg, np.vstack([line_a, line_b, speck]), width_mm=1.25))
            self.assertTrue(r["ok"], r["message"])
            self.assertEqual(len(r["boxes"]), 2, r)
            (a, b) = sorted(r["boxes"])
            self.assertTrue(a[0] < 62 and a[2] > 108 and a[1] < 100 < a[3])
            self.assertTrue(b[0] < 400 < b[2] and b[1] < 282 and b[3] > 318)
            self.assertEqual(len(r["dropped"]), 1)

    def test_check_only_inside_the_erase_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = sim_camera(tmp)
            ink = np.column_stack([np.linspace(60, 110, 35), np.full(35, 100.0)])
            r = c.check(cam.sim_photo(c.cfg, ink), roi=(200, 200, 300, 300))
            self.assertTrue(r["ok"])
            self.assertEqual(r["boxes"], [])

    def test_whole_board_finds_ink_outside_the_erase_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = sim_camera(tmp)
            ink = np.column_stack([np.linspace(60, 110, 35), np.full(35, 100.0)])
            r = c.check(cam.sim_photo(c.cfg, ink), roi=cam.check_region(c.cfg, 500, 400))
            self.assertTrue(r["ok"], r["message"])
            self.assertEqual(len(r["boxes"]), 1, r)

    def test_locate_finds_all_markers(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = sim_camera(tmp).locate(cam.sim_photo(cam.Camera("sim").cfg, []))
            self.assertTrue(r["ok"], r["message"])
            self.assertEqual(r["markers"], [0, 1, 2, 3])

    def test_simulated_ink_lands_in_drawbot_board_mm(self):
        from motion import simrobot
        c = simrobot.board_corners()
        T = board.frame_from_3_points(*[[v * 1000 for v in c[k]] for k in board.POINTS])
        o = np.array(c["origin"])                             # board x = base +y, board y (down) = base +x
        ink = [o + [0.20, 0.10, 0.0], o + [0.05, 0.30, 0.0], o + [0.05, 0.30, 0.05]]   # last one in the air
        mm = cam.ink_to_board_mm(ink, T)
        np.testing.assert_allclose(mm, [[100, 200], [300, 50]], atol=1e-6)


class Robot:
    """Stands in for FrankaClient's status and records what the loop sends."""

    def __init__(self):
        self.sent, self.status, self.t = [], {"mode": "idle"}, 100.0

    def finish(self, stopped=False):
        self.t += 10
        self.status = {"mode": "idle", "finished": {"t": self.t}, "done": {"stopped": stopped}}


def make(robot, answers, auto=True, pose=True, first="erase"):
    answers = list(answers)
    return EraseLoop(auto=auto, step_n=2.0, force=6.0, max_force=20.0, first=first, now=robot.t,
                     home=lambda: robot.sent.append(("home",)),
                     erase=lambda boxes, f: robot.sent.append(("erase", len(boxes), f)),
                     check=lambda: answers.pop(0),
                     to_erase_pose=(lambda: robot.sent.append(("pose",))) if pose else None)


def ink(n):
    return {"ok": True, "boxes": [[0, 0, 10, 10]] * n, "message": f"{n} box(es)"}


CLEAN = {"ok": True, "boxes": [], "message": "no ink left"}


def run(loop, robot, until=("asking",), steps=40):
    for _ in range(steps):
        if not loop.active or loop.stage in until:
            return
        if loop.stage in ("erasing", "homing", "to_pose"):
            robot.finish()
        loop.tick(robot.status, now=robot.t + 0.5)
        loop.tick(robot.status, now=robot.t + 2.0)            # past the settle time


class Loop(unittest.TestCase):
    def test_auto_raises_the_force_and_erases_the_boxes_until_clean(self):
        r = Robot()
        loop = make(r, [ink(2), ink(1), CLEAN])
        run(loop, r)
        self.assertEqual(loop.stage, "clean")
        self.assertEqual(r.sent, [("home",), ("pose",), ("erase", 2, 8.0), ("home",), ("pose",), ("erase", 1, 10.0),
                                  ("home",)])

    def test_auto_stops_after_three_extra_rounds(self):
        r = Robot()
        loop = make(r, [ink(1)] * 5, pose=False)
        run(loop, r)
        self.assertEqual(loop.stage, "ink_left")
        self.assertEqual(loop.round, MAX_ROUNDS)
        self.assertEqual([s for s in r.sent if s[0] == "erase"], [("erase", 1, 8.0), ("erase", 1, 10.0),
                                                                  ("erase", 1, 12.0)])

    def test_manual_asks_then_uses_the_force_the_user_chose(self):
        r = Robot()
        loop = make(r, [ink(3), CLEAN], auto=False, pose=False)
        run(loop, r)
        self.assertEqual(loop.stage, "asking")
        self.assertEqual(loop.suggested, 8.0)
        loop.approve(9.5, now=r.t)
        run(loop, r)
        self.assertEqual(loop.stage, "clean")
        self.assertIn(("erase", 3, 9.5), r.sent)

    def test_waits_for_the_robot_not_for_an_old_idle(self):
        r = Robot()
        r.status = {"mode": "idle", "finished": {"t": 50.0}}   # from a move before the loop started
        loop = make(r, [CLEAN])
        loop.tick(r.status, now=r.t + 1)
        self.assertEqual(loop.stage, "erasing")
        self.assertEqual(r.sent, [])

    def test_stop_button_and_robot_errors_end_the_loop(self):
        r = Robot()
        loop = make(r, [CLEAN])
        r.finish(stopped=True)
        loop.tick(r.status, now=r.t)
        self.assertEqual(loop.stage, "stopped")
        r2 = Robot()
        loop = make(r2, [CLEAN])
        loop.tick({"mode": "error", "error": "reflex"}, now=r2.t)
        self.assertEqual(loop.stage, "failed")

    def test_a_blocked_move_ends_the_loop_with_the_reason(self):
        r = Robot()
        loop = EraseLoop(auto=True, step_n=2, force=6, max_force=20, first="check", now=r.t,
                         home=lambda: "dry run: the eraser would hit the board", erase=None, check=None)
        self.assertEqual(loop.stage, "failed")
        self.assertIn("would hit the board", loop.message)

    def test_check_first_goes_home_and_a_failed_photo_stops(self):
        r = Robot()
        loop = make(r, [{"ok": False, "boxes": [], "message": "markers hidden"}], first="check")
        self.assertEqual(r.sent, [("home",)])
        run(loop, r)
        self.assertEqual(loop.stage, "failed")
        self.assertIn("markers hidden", loop.message)


if __name__ == "__main__":
    unittest.main()
