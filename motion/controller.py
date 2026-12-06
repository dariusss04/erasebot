"""Cartesian impedance controller: the robot behaves like a spring-damper around a target pose.

    tau = J^T ( K e + D (v_d - v) ) + coriolis + tau_nullspace

e  = (target - current) position and orientation error, 6 values, base frame
v  = J dq, current tool velocity; v_d = target velocity (damping on -v alone would brake every motion)
K  = stiffness: stiff along the board, soft into it, so force ~ k_normal * depth behind the surface
D  = damping, 2 sqrt(K) (critical damping for a unit mass, as in the libfranka example)
No gravity term: the FCI (and our MuJoCo setup) already compensates gravity.

Pure numpy, the same function for the simulator and the real robot.
"""
import numpy as np

# Nm per 1 ms tick, a quarter of the FR3 limit (1000 Nm/s): commands lost on the way to the robot make it compare
# two commands 2-3 ms apart. At 0.5 Nm per tick that reached the limit during the approach (2026-11-30,
# controller_torque_discontinuity with 0 lost ticks on our side and 0.53 ms slowest tick).
MAX_DTAU = 0.25
STATS = {"ticks": 0, "capped": 0, "wanted": 0.0}   # how hard the step cap works this session (for error messages)
TAU_LIMIT = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]) * 0.9   # Nm, 90 % of the FR3 joint torque limits
# First-order low-pass on every command, 100 Hz at 1 kHz: what libfranka's C++ control() applies by default,
# but pylibfranka's readOnce/writeOnce does not. Without it, noise in the measured joint speed (times the
# damping gain) makes the torque jump tick to tick: controller_torque_discontinuity, joint_velocity_violation.
LOWPASS = 0.001 / (0.001 + 1 / (2 * np.pi * 100.0))


def orientation_error(R_target, R):
    """Rotation vector (axis * angle) that turns R into R_target, in the base frame.
    Euler angles can't be subtracted (order-dependent, jumps at +-pi); the rotation vector can, for small errors."""
    dR = R_target @ R.T
    angle = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def stiffness(R_board, k_plane=1000.0, k_normal=600.0, k_rot=30.0, free_spin=False):
    # 2000 N/m and 60 Nm/rad tripped controller_torque_discontinuity on the real FR3: with critical damping, noise
    # in the measured joint speed became torque jumps. Franka's own example uses 150 N/m and 10 Nm/rad.
    """6x6 stiffness in the base frame: k_plane along the board, k_normal across it, k_rot for orientation.
    free_spin: no spring for turning about the board normal. Pen and eraser pad are round, so that spin does not
    matter, and holding it fixed can force the wrist into a joint limit (joint_velocity_violation)."""
    K_board = np.diag([k_plane, k_plane, k_normal])
    K = np.zeros((6, 6))
    K[:3, :3] = R_board @ K_board @ R_board.T     # rotate the board-frame spring into the base frame
    n = R_board[:, 2]
    # free_spin: a weak spin spring (10 %) instead of none: with none, the wrist drifted over a long zig-zag
    K[3:, 3:] = k_rot * (np.eye(3) - 0.9 * np.outer(n, n)) if free_spin else np.eye(3) * k_rot
    return K


def damping(K, k_rot=None, R_board=None):
    """Critical damping 2 sqrt(K), done on the eigenvalues so a rotated K stays correct. With k_rot and R_board, a
    free spin (no stiffness about the board normal) still gets its damping, so it does not swing."""
    w, V = np.linalg.eigh(K)
    D = V @ np.diag(2 * np.sqrt(np.clip(w, 0, None))) @ V.T
    if k_rot is not None and R_board is not None:
        n = R_board[:, 2]
        spin = n @ K[3:, 3:] @ n
        if spin < k_rot - 1e-9:                       # a weak spin spring still gets full damping, so it does not swing
            D[3:, 3:] += (2 * np.sqrt(k_rot) - 2 * np.sqrt(spin)) * np.outer(n, n)
    return D


# FR3 joint limits. Near a limit the FR3 allows almost no joint speed, so a joint pressed there by the task trips
# joint_velocity_violation even when moving slowly (2026-11-30: joint 3 at 0.2 deg from its limit).
Q_MIN = np.array([-2.7437, -1.7837, -2.9007, -3.0421, -2.8065, 0.5445, -3.0159])
Q_MAX = np.array([2.7437, 1.7837, 2.9007, -0.1518, 2.8065, 4.5169, 3.0159])
LIMIT_MARGIN, LIMIT_K = 0.15, 30.0   # rad, Nm/rad: up to 4.5 Nm push-back near a limit


def limit_torque(q):
    """A soft spring in the last LIMIT_MARGIN before each joint limit, pushing the joint back."""
    return LIMIT_K * (np.clip(Q_MIN + LIMIT_MARGIN - q, 0, None) - np.clip(q - (Q_MAX - LIMIT_MARGIN), 0, None))


def torque(q, dq, J, pos, R, coriolis, pos_d, R_d, K, D, q_rest, tau_last, k_null=10.0, v_d=np.zeros(3), rate=True,
           friction=None, friction_speed=0.02):
    """One control tick. All arrays numpy. v_d = target linear velocity (target orientation is constant).
    friction (7,): joint friction compensation, Nm, pushed in the direction the plan moves each joint (from v_d),
    faded in smoothly over friction_speed rad/s. Returns the joint torques (7,) to command; rate=False returns
    them before the filter (diagnostics)."""
    e = np.concatenate([pos_d - pos, orientation_error(R_d, R)])
    v6 = np.concatenate([v_d, np.zeros(3)])
    tau_task = J.T @ (K @ e + D @ (v6 - J @ dq))
    # Nullspace: the 7th DoF lets the elbow drift without moving the tool. Pull it gently to q_rest,
    # projected so it never pushes the tool.
    # 7x6 pseudoinverse, damped least squares: one 6x6 solve instead of an SVD every tick (cheaper, and it stays
    # bounded near singular poses). pinv(J.T) is its transpose.
    J_pinv = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), np.eye(6))
    N = np.eye(7) - J.T @ J_pinv.T
    tau_null = N @ (k_null * (q_rest - q) - 2 * np.sqrt(k_null) * dq)
    tau = tau_task + tau_null + coriolis + limit_torque(q)
    if friction is not None and np.any(friction):
        # Planned, not measured, joint speed: measured speed is noisy and zero exactly when friction sticks.
        tau = tau + friction * np.tanh(J_pinv @ v6 / friction_speed)
    return rate_limit(tau, tau_last) if rate else tau


def rate_limit(tau, tau_last):
    """The command actually sent: low-passed, at most MAX_DTAU change per tick, never past TAU_LIMIT.
    Each of the three protects against a reflex that stops the robot."""
    step = LOWPASS * (tau - tau_last)
    big = float(np.abs(step).max())
    STATS["ticks"] += 1
    STATS["capped"] += big > MAX_DTAU
    STATS["wanted"] = max(STATS["wanted"], big)
    return np.clip(tau_last + np.clip(step, -MAX_DTAU, MAX_DTAU), -TAU_LIMIT, TAU_LIMIT)


def warm_up(s, K, D, friction=None):
    """A few throwaway control steps on the current state, before a torque session starts. The first call into
    each numpy routine is slow (loading, first memory use); paid here, it cannot make the session's first tick late."""
    for _ in range(3):
        torque(s["q"], s["dq"], s["J"], s["pos"], s["R"], s["coriolis"], s["pos"], s["R"], K, D, s["q"], np.zeros(7),
               v_d=np.zeros(3), friction=friction)
