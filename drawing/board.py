"""The board from the 3-point touch, and DrawBot strokes in the robot's units and frame.

DrawBot frame: mm, origin at the top-left corner, x along the top edge, y down, z into the board.
motion frame: m, z out of the board. Flipping z alone would make the frame left-handed
(a mirrored drawing), so y flips too: a stroke point (x, y) becomes (x, -y).
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

POINTS = {"origin": "top-left", "xaxis": "top-right", "yaxis": "bottom-right"}
SQUARE_WARN_MM = 10.0


def _unit(v, what):
    length = math.sqrt(sum(c * c for c in v))
    if length < 1.0:
        raise ValueError(f"{what}: the points are too close together or in one line")
    return [c / length for c in v]


def frame_from_3_points(p1, p2, p3, press_mm=0.0):
    """Return a 4x4 pose as nested lists. x along the top edge, y down the board, z into the board.
    From DrawBot's calibration.py, unchanged."""
    x = _unit([p2[i] - p1[i] for i in range(3)], "P1 to P2")
    d = [p3[i] - p1[i] for i in range(3)]
    z = _unit([x[1] * d[2] - x[2] * d[1], x[2] * d[0] - x[0] * d[2], x[0] * d[1] - x[1] * d[0]], "P1, P2, P3")
    y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]]
    origin = [p1[i] + press_mm * z[i] for i in range(3)]
    return [[x[i], y[i], z[i], origin[i]] for i in range(3)] + [[0.0, 0.0, 0.0, 1.0]]


def board_size(o, tr, br):
    """Width along the top edge, height down the board, and how far br is from square, all mm."""
    o, tr, br = (np.asarray(p, float) for p in (o, tr, br))
    xv = tr - o
    width = np.linalg.norm(xv)
    v = br - o
    along = v @ (xv / width)
    return float(width), float(np.linalg.norm(v - along * xv / width)), float(along - width)


def to_robot(T_mm):
    """DrawBot board frame (mm, z into the board) to the motion frame (m, z out)."""
    T = np.array(T_mm, float)
    T[:3, 3] /= 1000.0
    T[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    return T


def polylines(strokes):
    """Stroke points (mm, y down) to board-frame polylines (m) for motion."""
    return [np.array([[x / 1000.0, -y / 1000.0] for x, y in s.points]) for s in strokes]


def save(path, points_m, pen_mm):
    """points_m: {"origin": [x, y, z], ...} pen tip in the robot base frame, m."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"points_m": points_m, "pen_mm": pen_mm, "measured": datetime.now(timezone.utc).isoformat()}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load(path):
    """(T_mm, width_mm, height_mm, data) from a saved touch, or None."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mm = [[c * 1000.0 for c in data["points_m"][k]] for k in POINTS]
        w, h, _ = board_size(*mm)
        return frame_from_3_points(*mm), w, h, data
    except (OSError, KeyError, ValueError):
        return None
