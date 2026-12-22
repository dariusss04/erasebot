"""Board frame from 3 touches and the conversion to the robot frame. Run from the repository root."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drawing import board                                       # noqa: E402
from drawing.strokes import Stroke                              # noqa: E402
from motion import trajectory                          # noqa: E402

# An upright board in front of the robot: top-left, top-right, bottom-right, mm, robot base frame.
O, TR, BR = [500.0, 300.0, 600.0], [500.0, -100.0, 600.0], [500.0, -100.0, 300.0]


class Board(unittest.TestCase):
    def test_size_and_square(self):
        w, h, off = board.board_size(O, TR, BR)
        self.assertAlmostEqual(w, 400.0)
        self.assertAlmostEqual(h, 300.0)
        self.assertAlmostEqual(off, 0.0)

    def test_stroke_point_lands_where_drawbot_puts_it(self):
        T_mm = np.array(board.frame_from_3_points(O, TR, BR))
        p = (100.0, 50.0)                                            # 100 mm right, 50 mm down
        expected = T_mm[:3, 3] + p[0] * T_mm[:3, 0] + p[1] * T_mm[:3, 1]
        T = board.to_robot(T_mm)
        got = trajectory.to_base(T, np.array([[*board.polylines([Stroke([p])])[0][0], 0.0]]))[0]
        np.testing.assert_allclose(got * 1000, expected, atol=1e-9)
        self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0)       # still right-handed, no mirror
        np.testing.assert_allclose(T[:3, 2], [-1, 0, 0], atol=1e-12)  # z out of the board, towards the robot

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "board.json"
            board.save(path, dict(zip(board.POINTS, ([c / 1000 for c in p] for p in (O, TR, BR)))), 120.0)
            T_mm, w, h, data = board.load(path)
            self.assertAlmostEqual(w, 400.0)
            self.assertEqual(data["pen_mm"], 120.0)
        self.assertIsNone(board.load(Path(d) / "missing.json"))


if __name__ == "__main__":
    unittest.main()
