"""Paths on the board, timed for the controller. Pure numpy, no ROS, no robot.

Board frame: origin at a board corner, x and y in the board plane, z out of the board (towards the robot).
All units SI (m, s, N). DrawBot strokes are in mm: divide by 1000 before calling.

Erasing and drawing use the same builder: a list of polylines on the board.
For each polyline: hover above the start, press down, follow it in contact, lift.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Motion:
    hover_m: float = 0.05        # height above the board for moves between polylines
    stage_m: float = 0.15        # first move out to this height above the path's start, then turn onto the board
                                 # there: turning near the base (home pose) brought the arm close to hitting itself
    depth_m: float = 0.015       # target behind the surface while in contact; force ~ k_normal * depth
    v_contact: float = 0.10      # m/s along the board
    v_free: float = 0.25         # m/s above the board
    v_press: float = 0.02        # m/s for the last few mm onto the board: touching fast gives a force spike
    near_m: float = 0.02         # m above the board where the slow press starts (fast descent overshoots ~1 cm)
    accel: float = 0.5           # m/s^2, every segment
    corner_deg: float = 30.0     # in contact, stop only at corners sharper than this; smooth curves run through
    dt: float = 0.001            # sample time, 1 kHz like the robot


def zigzag(x_min, y_min, x_max, y_max, lane_m, overlap=0.2, there_and_back=False):
    """One polyline that sweeps a rectangle in lanes along x. lane_m = eraser width across the lane.
    there_and_back: wipe every lane left to right and back again before stepping to the next one."""
    step = lane_m * (1 - overlap)
    half = lane_m / 2
    # Lane centres: first and last lane touch the rectangle edges, the rest evenly spaced.
    n = max(1, int(np.ceil((y_max - y_min - lane_m) / step)) + 1)
    ys = np.linspace(y_min + half, y_max - half, n) if y_max - y_min > lane_m else [(y_min + y_max) / 2]
    xa, xb = x_min + half, x_max - half
    pts = []
    for i, y in enumerate(ys):
        if there_and_back:
            pts += [(xa, y), (xb, y), (xa, y)]
        else:
            pts += [(xa, y), (xb, y)] if i % 2 == 0 else [(xb, y), (xa, y)]
    return np.array(pts)


def trapezoid(length, v, a, dt):
    """Arc length s(t) sampled every dt, trapezoidal speed profile (Siciliano 4.2.1). Triangle if too short."""
    if length <= 0:
        return np.zeros(1)
    t_acc = min(v / a, np.sqrt(length / a))
    v_peak = a * t_acc
    t_total = 2 * t_acc + (length - a * t_acc**2) / v_peak
    t = np.arange(0, t_total + dt, dt)
    s = np.where(t < t_acc, 0.5 * a * t**2,
        np.where(t <= t_total - t_acc, 0.5 * a * t_acc**2 + v_peak * (t - t_acc),
                 length - 0.5 * a * np.clip(t_total - t, 0, None)**2))
    s[-1] = length
    return np.clip(s, 0, length)


def _line(p0, p1, v, a, dt):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0)
    s = trapezoid(length, v, a, dt)
    return p0 + np.outer(s / length if length else s * 0, p1 - p0)


def _path(pts, v, a, dt):
    """One trapezoid over the whole polyline, positions by arc length. Corners are passed at speed."""
    pts = np.asarray(pts, float)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    s = trapezoid(cum[-1], v, a, dt)
    return np.column_stack([np.interp(s, cum, pts[:, k]) for k in range(pts.shape[1])])


def split_at_corners(pts, corner_deg):
    """Pieces of a polyline, cut where the direction turns by more than corner_deg (the robot stops there)."""
    pts = np.asarray(pts, float)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9])
    pts = pts[keep]                                   # repeated points have no direction
    if len(pts) < 3:
        return [pts]
    d = np.diff(pts, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    turn = np.degrees(np.arccos(np.clip(np.sum(d[:-1] * d[1:], axis=1), -1, 1)))
    cuts = np.flatnonzero(turn > corner_deg) + 1      # index of the corner point
    bounds = [0, *cuts, len(pts) - 1]
    return [pts[i:j + 1] for i, j in zip(bounds[:-1], bounds[1:])]


def build(polylines, m=Motion(), start=None, marks=None):
    """Timed path in the board frame.

    Returns (t, pos, contact): t (N,), pos (N, 3) board-frame targets, contact (N,) True while pressing.
    marks: a list that gets the index where each slow press starts (tool still in the air, for taring the force).
    In contact, each piece between sharp corners is one trapezoid: a curve sampled every mm runs smoothly,
    a zigzag turn or the corner of an "L" is a stop.
    """
    above = lambda p: np.array([p[0], p[1], m.hover_m])
    down = lambda p: np.array([p[0], p[1], -m.depth_m])
    pos, contact = [], []
    here = np.asarray(start, float) if start is not None else above(polylines[0][0])

    def add(seg, touching):
        pos.append(seg)
        contact.append(np.full(len(seg), touching))

    for line in polylines:
        line = np.asarray(line, float)
        add(_line(here, above(line[0]), m.v_free, m.accel, m.dt), False)
        near = np.array([line[0][0], line[0][1], m.near_m])
        add(_line(above(line[0]), near, m.v_free / 2, m.accel, m.dt), False)
        if marks is not None:
            marks.append(sum(len(p) for p in pos))
        add(_line(near, down(line[0]), m.v_press, m.accel, m.dt), False)   # slow press, the spring takes over at the surface
        for piece in split_at_corners(line, m.corner_deg):
            add(_path([down(p) for p in piece], m.v_contact, m.accel, m.dt), True)
        add(_line(down(line[-1]), above(line[-1]), m.v_free / 2, m.accel, m.dt), False)
        here = above(line[-1])

    pos = np.vstack(pos)
    return np.arange(len(pos)) * m.dt, pos, np.concatenate(contact)


def to_base(T_base_board, pos):
    """Board-frame points (N, 3) to robot base frame."""
    return pos @ T_base_board[:3, :3].T + T_base_board[:3, 3]


def tool_rotation(T_base_board, R_now=None):
    """Tool z points into the board (along -z of the board). Tool x along board x, or, given the current
    tool rotation R_now, as close to the current tool x as possible: the wrist then barely turns."""
    if R_now is None:
        return T_base_board[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    z = -T_base_board[:3, 2]
    x = R_now[:, 0] - (R_now[:, 0] @ z) * z
    if np.linalg.norm(x) < 1e-6:                      # tool x points along the normal: fall back to board x
        x = T_base_board[:3, 0]
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])
