"""Turn an ink mask into a short list of circles in whiteboard millimetres.

The board is divided into grid cells of ``cell_mm``. For every cell that
contains ink, one circle is returned: the smallest circle enclosing the ink
pixels of that cell. Together the circles cover every ink pixel, long strokes
become a chain of small circles instead of one huge one, and no circle is
larger than a cell.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import BoardConfig
from .rectify import apply_homography

Circle = tuple[float, float, float]  # (x_mm, y_mm, r_mm), r = radius of the ink
Box = tuple[float, float, float, float]  # (x_min, y_min, x_max, y_max) in mm, edges of the ink


def mask_to_circles(mask: np.ndarray, cfg: BoardConfig) -> list[Circle]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    cell_px = max(1, int(round(cfg.cell_mm * cfg.px_per_mm)))
    cell_ids = (ys // cell_px).astype(np.int64) * (mask.shape[1] // cell_px + 1) + xs // cell_px

    order = np.argsort(cell_ids, kind="stable")
    xs, ys, cell_ids = xs[order], ys[order], cell_ids[order]
    starts = np.flatnonzero(np.r_[True, cell_ids[1:] != cell_ids[:-1]])
    ends = np.r_[starts[1:], len(cell_ids)]

    half_pixel_diagonal = 0.5 * np.sqrt(2.0)  # a pixel is a square, not a point
    circles: list[Circle] = []
    for a, b in zip(starts, ends):
        pts = np.column_stack([xs[a:b], ys[a:b]]).astype(np.float32)
        (u, v), r_px = cv2.minEnclosingCircle(pts)
        x_mm, y_mm = apply_homography(cfg.canvas_to_board, [[u, v]])[0]
        r_mm = (r_px + half_pixel_diagonal) / cfg.px_per_mm
        circles.append((round(float(x_mm), 2), round(float(y_mm), 2), round(float(r_mm) + 0.005, 2)))
    return _drop_contained(circles)


def _drop_contained(circles: list[Circle]) -> list[Circle]:
    """Remove circles that lie completely inside another one (stroke ends clipping a cell corner)."""
    kept: list[Circle] = []
    for i, (x, y, r) in enumerate(circles):
        inside_other = False
        for j, (x2, y2, r2) in enumerate(circles):
            if i == j:
                continue
            contained = np.hypot(x - x2, y - y2) + r <= r2
            # Two identical circles: keep the first one only.
            if contained and not (r == r2 and x == x2 and y == y2 and i < j):
                inside_other = True
                break
        if not inside_other:
            kept.append((x, y, r))
    return kept


def mask_to_boxes(mask: np.ndarray, cfg: BoardConfig) -> list[Box]:
    """Bounding boxes of the ink, one per group of ink, in whiteboard millimetres.

    Made for an eraser, which wipes in straight strokes: each box can be cleared
    with a few parallel passes instead of visiting many circles.

    Ink blobs closer together than ``merge_gap_mm`` (about the eraser width)
    belong to one group, because the eraser would wipe across the gap anyway.
    Blobs farther apart get separate boxes, so the empty board between two
    drawings is not wiped. Boxes that overlap are merged, so no part of the
    board is listed twice. A box is the tight rectangle around the ink: add the
    eraser's own margin when planning the path.
    """
    if not mask.any():
        return []
    gap_px = max(1, int(round(cfg.merge_gap_mm * cfg.px_per_mm)))
    # Two blobs join when their distance is below the gap: grow each by half of it.
    half = gap_px // 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1))
    grown = cv2.dilate(mask.astype(np.uint8), kernel)
    count, labels = cv2.connectedComponents(grown, connectivity=8)
    ys, xs = np.nonzero(mask)
    group = labels[ys, xs]

    boxes_px = []
    for g in range(1, count):
        sel = group == g
        if sel.any():
            boxes_px.append([xs[sel].min(), ys[sel].min(), xs[sel].max(), ys[sel].max()])
    boxes_px = _merge_overlapping(boxes_px)

    boxes: list[Box] = []
    for u0, v0, u1, v1 in boxes_px:
        # Pixel indices are pixel centres; the ink reaches half a pixel further.
        corners = apply_homography(cfg.canvas_to_board, [[u0 - 0.5, v0 - 0.5], [u1 + 0.5, v1 + 0.5]])
        (xa, ya), (xb, yb) = corners
        boxes.append(
            (round(float(min(xa, xb)), 2), round(float(min(ya, yb)), 2),
             round(float(max(xa, xb)), 2), round(float(max(ya, yb)), 2))
        )
    return sorted(boxes)


def _merge_overlapping(boxes: list[list[int]]) -> list[list[int]]:
    """Replace boxes that overlap by their common bounding box, until none overlap."""
    boxes = [list(b) for b in boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                if a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]:
                    boxes[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def boxes_cover(mask: np.ndarray, boxes: list[Box], cfg: BoardConfig) -> np.ndarray:
    """Boolean image of everything inside the boxes (for checks and debugging)."""
    covered = np.zeros(mask.shape, bool)
    for x0, y0, x1, y1 in boxes:
        (ua, va), (ub, vb) = apply_homography(cfg.board_to_canvas, [[x0, y0], [x1, y1]])
        u0, u1 = sorted((ua, ub))
        v0, v1 = sorted((va, vb))
        covered[max(0, int(np.ceil(v0))) : int(np.floor(v1)) + 1, max(0, int(np.ceil(u0))) : int(np.floor(u1)) + 1] = True
    return covered


def circles_cover(mask: np.ndarray, circles: list[Circle], cfg: BoardConfig) -> np.ndarray:
    """Boolean image of everything inside the circles (for checks and debugging)."""
    covered = np.zeros(mask.shape, np.uint8)
    for x, y, r in circles:
        u, v = apply_homography(cfg.board_to_canvas, [[x, y]])[0]
        yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
        covered |= ((xx - u) ** 2 + (yy - v) ** 2 <= (r * cfg.px_per_mm) ** 2).astype(np.uint8)
    return covered.astype(bool)
