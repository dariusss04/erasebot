"""Trajectory and controller checks. No ROS, no robot. Run: python -m unittest discover -s test"""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from motion import controller, sim, trajectory


class Trajectory(unittest.TestCase):
    def test_zigzag_covers_the_area(self):
        lane = 0.10
        pts = trajectory.zigzag(0.0, 0.0, 0.30, 0.40, lane)
        ys = np.unique(pts[:, 1])
        self.assertAlmostEqual(ys.min() - lane / 2, 0.0)            # first lane touches the bottom edge
        self.assertAlmostEqual(ys.max() + lane / 2, 0.40)           # last lane touches the top edge
        self.assertTrue(np.all(np.diff(ys) <= lane * (1 - 0.2) + 1e-12))   # lanes overlap by at least 20 %

    def test_zigzag_there_and_back_wipes_each_lane_twice(self):
        pts = trajectory.zigzag(0.0, 0.0, 0.30, 0.12, 0.04, overlap=0.3, there_and_back=True)
        lanes = pts.reshape(-1, 3, 2)
        np.testing.assert_allclose(lanes[:, 0, 0], 0.02)               # every lane starts left,
        np.testing.assert_allclose(lanes[:, 1, 0], 0.28)               # goes right,
        np.testing.assert_allclose(lanes[:, 2], lanes[:, 0])           # and comes back on the same lane
        self.assertTrue(np.all(np.diff(lanes[:, 0, 1]) > 0))           # then one lane further, never back up
        self.assertTrue(np.all(np.diff(lanes[:, 0, 1]) <= 0.04 * 0.7 + 1e-12))   # with at least 30 % overlap

    def test_approach_moves_out_before_turning(self):
        line = np.array([[0.10, 0.25], [0.20, 0.25]])
        m = trajectory.Motion(v_contact=0.05)
        log = sim.run([line], m)
        T = log["board"]
        stage = T[:3, 3] + T[:3, :3] @ np.array([0.10, 0.25, m.stage_m])
        before = log["pos"][:np.argmax(log["contact"])]                 # everything before the first contact
        self.assertLess(np.linalg.norm(before - stage, axis=1).min(), 0.01)   # it went out to the staging point

    def test_free_spin_has_a_weak_spring_and_full_damping(self):
        R = Rotation.from_euler("xyz", [180, 10, 30], degrees=True).as_matrix()
        n = R[:, 2]
        K = controller.stiffness(R, k_rot=30.0, free_spin=True)
        D = controller.damping(K, 30.0, R)
        self.assertAlmostEqual(n @ K[3:, 3:] @ n, 3.0)                    # spinning about the normal: 10 % spring
        tilt = np.cross(n, [1.0, 0, 0]); tilt /= np.linalg.norm(tilt)
        self.assertAlmostEqual(tilt @ K[3:, 3:] @ tilt, 30.0)             # tilting: the full spring
        self.assertAlmostEqual(n @ D[3:, 3:] @ n, 2 * np.sqrt(30.0))      # the spin is still damped

    def test_tracking_pushes_joints_back_from_their_limits(self):
        q = controller.Q_MAX - 0.05
        tau = controller.torque(q, np.zeros(7), np.eye(6, 7), np.zeros(3), np.eye(3), np.zeros(7), np.zeros(3),
                                np.eye(3), np.zeros((6, 6)), np.zeros((6, 6)), q, np.zeros(7), rate=False)
        self.assertTrue(np.all(tau < 0))                                   # every joint pushed away from its limit

    def test_trapezoid_respects_speed_and_acceleration(self):
        for length in (0.002, 0.3):                                  # triangle and trapezoid
            s = trajectory.trapezoid(length, v=0.1, a=0.5, dt=0.001)
            v = np.diff(s) / 0.001
            self.assertAlmostEqual(s[-1], length)
            self.assertLessEqual(v.max(), 0.1 + 1e-9)
            self.assertLessEqual(np.abs(np.diff(v) / 0.001).max(), 0.5 + 1e-6)

    def test_path_has_no_jumps_and_presses_at_depth(self):
        m = trajectory.Motion()
        t, pos, contact = trajectory.build([trajectory.zigzag(0, 0, 0.2, 0.2, 0.1)], m)
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
        self.assertLessEqual(step.max(), m.v_free * m.dt + 1e-9)
        np.testing.assert_allclose(pos[contact, 2], -m.depth_m)


class Controller(unittest.TestCase):
    def test_orientation_error_is_the_rotation_vector(self):
        a = 0.3
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        np.testing.assert_allclose(controller.orientation_error(Rz, np.eye(3)), [0, 0, a], atol=1e-12)

    def test_torque_rate_is_limited(self):
        J = np.eye(6, 7)
        tau = controller.torque(np.zeros(7), np.zeros(7), J, np.zeros(3), np.eye(3), np.zeros(7),
                                np.array([1.0, 0, 0]), np.eye(3), np.eye(6) * 1000, np.zeros((6, 6)), np.zeros(7), np.zeros(7))
        self.assertLessEqual(np.abs(tau).max(), controller.MAX_DTAU)


class Simulation(unittest.TestCase):
    def test_erase_lane_force_and_accuracy(self):
        log = sim.run([np.array([[0.10, 0.25], [0.30, 0.25]])], k_normal=600.0)
        c = log["contact"]
        self.assertAlmostEqual(log["force"][c].mean(), 600 * 0.015, delta=1.0)     # spring law: 9 N
        T = log["board"]
        xy = ((log["pos"] - T[:3, 3]) @ T[:3, :3])[c, :2]
        xy_d = ((log["target"] - T[:3, 3]) @ T[:3, :3])[c, :2]
        # within 10 mm: at 9 N and 100 mm/s the eraser lags by friction / k_plane (3.6 N / 1000 N/m) plus dynamics;
        # the softer 1000 N/m avoids torque-discontinuity reflexes on the real FR3, and lanes overlap by 20 mm
        self.assertLess(np.abs(xy - xy_d).max(), 0.010)


if __name__ == "__main__":
    unittest.main()
