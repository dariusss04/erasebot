"""Dry run of moves in the simulator with the board from the 3-point touch (motion.dryrun)."""
import unittest

import numpy as np

from motion import dryrun, franka, sim

# The simulated board as the app sees it after the 3-point touch (simrobot.board_corners, board.to_robot): origin at
# the touched top-left corner, x along the top edge (base +y), y up (DrawBot's "down" is base +x), z out of the board.
T = np.array([[0.0, -1.0, 0.0, sim.BOARD_CORNER[0]], [1.0, 0.0, 0.0, sim.BOARD_CORNER[1]],
              [0.0, 0.0, 1.0, sim.BOARD_CORNER[2]], [0.0, 0.0, 0.0, 1.0]])
SIZE = (sim.BOARD_SIZE[1], sim.BOARD_SIZE[0])          # 500 mm along the top edge, 400 mm down
HOME = dict(v=0.3, lift_v=0.05, k_joint=list(franka.K_JOINT))
PEN = 130.0


def pad_pose(tilt=60.0):
    return franka.eraser_pose(tilt, 55.0, 105.0, 177.0)


class DryRun(unittest.TestCase):
    def test_going_to_the_ready_pose_from_above_the_board_is_safe(self):
        r = dryrun.check("go_home", HOME, sim.HOME, T, SIZE, PEN, pad_pose())
        self.assertTrue(r["ok"], r["message"])
        self.assertLess(r["seconds"], 30)

    def test_a_home_that_puts_the_pen_into_the_board_is_refused(self):
        q_low = [0.0, 0.6, 0.0, -1.6, 0.0, 2.2, 0.785]            # tool tip 5 cm below the board surface
        self.assertLess(franka.tool_position(q_low, PEN)[2], sim.BOARD_CORNER[2])
        r = dryrun.check("go_home", dict(HOME, q_target=q_low), sim.HOME, T, SIZE, PEN, pad_pose())
        self.assertFalse(r["ok"])
        self.assertIn("would hit the board", r["message"])

    def test_without_a_board_only_the_table_counts(self):
        r = dryrun.check("go_home", HOME, sim.HOME, None, None, PEN)
        self.assertTrue(r["ok"], r["message"])

    def test_go_pose_straight_down_onto_the_board_is_refused(self):
        s = dryrun.DryArm(dryrun.build_model(T, SIZE))
        s.set_pen(sim.HAND_TCP + PEN / 1000)
        s.d.qpos[:7] = sim.HOME
        import mujoco
        mujoco.mj_forward(s.m, s.d)
        st = s.state()
        target = st["pos"].copy()
        target[2] = sim.BOARD_CORNER[2] - 0.03                    # 3 cm below the surface
        r = dryrun.check("go_pose", dict(pos=target, R=st["R"], clear_m=0.0), sim.HOME, T, SIZE, PEN)
        self.assertFalse(r["ok"], r["message"])


if __name__ == "__main__":
    unittest.main()
