"""The complete camera pipeline: camera image -> "is there ink, and where".

    image --(markers, homography)--> rectified top-down view
          --(compare with clean board)--> ink mask
          --(grid + enclosing circles)--> ink_present, [(x, y, r), ...] in mm
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import BoardConfig, load_config
from .rectify import apply_homography, detect_markers, estimate_homography, observed_mask, rectify
from .regions import Box, Circle, mask_to_boxes, mask_to_circles
from .segment import segment_ink


class RectificationError(RuntimeError):
    """The whiteboard could not be located in the image."""


@dataclass
class InspectionResult:
    ink_present: bool
    regions: list[Circle]            # (x_mm, y_mm, r_mm) in the whiteboard frame
    boxes: list[Box]                 # (x_min, y_min, x_max, y_max) mm, one per group of ink
    ink_area_mm2: float
    unobserved_fraction: float       # share of the drawing area that could not be checked
    markers_found: list[int]
    homography_source: str           # "markers" or "cached"
    reprojection_rms_mm: float       # marker fit error, nan when cached
    # Region that was inspected, as polygon corners in mm; None = the whole drawing area.
    roi: list | None = None
    # Images for debugging, not part of the interface to other modules.
    rectified: np.ndarray = field(repr=False, default=None)
    ink_mask: np.ndarray = field(repr=False, default=None)
    unobserved_mask: np.ndarray = field(repr=False, default=None)
    roi_mask: np.ndarray = field(repr=False, default=None)

    def to_dict(self) -> dict:
        rms = self.reprojection_rms_mm
        return {
            "ink_present": self.ink_present,
            "regions": [list(c) for c in self.regions],
            "boxes": [list(b) for b in self.boxes],
            "ink_area_mm2": round(self.ink_area_mm2, 1),
            "unobserved_fraction": round(self.unobserved_fraction, 4),
            "markers_found": self.markers_found,
            "homography_source": self.homography_source,
            "reprojection_rms_mm": None if np.isnan(rms) else round(rms, 3),
            "roi": self.roi,
        }


class WhiteboardInspector:
    """Holds the configuration, the clean-board reference and the last homography."""

    def __init__(self, cfg: BoardConfig, reference_bgr: np.ndarray | None = None):
        self.cfg = cfg
        self.reference = reference_bgr
        # Last homography found from markers. Reused when markers are hidden,
        # which is only correct if the camera is at the same pose as before.
        self.homography: np.ndarray | None = None

    @classmethod
    def from_files(cls, config_path: str | Path, reference_path: str | Path | None = None):
        cfg = load_config(config_path)
        reference = None
        if reference_path:
            reference = cv2.imread(str(reference_path), cv2.IMREAD_COLOR)
            if reference is None:
                raise FileNotFoundError(f"cannot read reference image: {reference_path}")
        return cls(cfg, reference)

    def locate_board(self, image_bgr: np.ndarray):
        """Return (H image->board, source, rms_mm, marker ids)."""
        detections = detect_markers(image_bgr, self.cfg)
        ids = sorted(detections)
        H, rms = estimate_homography(detections, self.cfg)
        if H is not None:
            self.homography = H
            return H, "markers", rms, ids
        if self.homography is not None:
            return self.homography, "cached", float("nan"), ids
        raise RectificationError(
            f"only {len(ids)} of the configured markers visible (ids {ids}), "
            f"need {self.cfg.min_markers}, and no earlier homography to fall back on"
        )

    def rectify(self, image_bgr, camera_matrix=None, dist_coeffs=None):
        """Undistort (if lens data is given) and warp to the top-down view."""
        image_bgr = undistort(image_bgr, camera_matrix, dist_coeffs)
        H, source, rms, ids = self.locate_board(image_bgr)
        return rectify(image_bgr, H, self.cfg), image_bgr, H, source, rms, ids

    def inspect(self, image_bgr, camera_matrix=None, dist_coeffs=None, roi=None) -> InspectionResult:
        """Inspect the board.

        ``roi`` restricts the inspection to a user-chosen region of the drawing
        area, in whiteboard millimetres: either a rectangle
        ``(x_min, y_min, x_max, y_max)`` or a polygon ``[(x, y), ...]`` with at
        least 3 corners. Ink outside it is ignored: it is not reported and does
        not make ``ink_present`` true. ``unobserved_fraction`` then refers to the
        region. None inspects the whole drawing area.
        """
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("inspect() needs a BGR colour image")
        polygon = normalize_roi(roi)
        inside = roi_mask(polygon, self.cfg)  # raises ValueError for a region off the drawing area
        rect, undistorted, H, source, rms, ids = self.rectify(image_bgr, camera_matrix, dist_coeffs)
        observed = observed_mask(undistorted.shape, H, self.cfg)
        mask, unobserved = segment_ink(rect, self.cfg, self.reference, observed)
        mask &= inside
        unobserved &= inside
        circles = mask_to_circles(mask, self.cfg)
        return InspectionResult(
            ink_present=bool(mask.any()),
            regions=circles,
            boxes=mask_to_boxes(mask, self.cfg),
            ink_area_mm2=float(mask.sum()) / self.cfg.px_per_mm**2,
            unobserved_fraction=float(unobserved[inside].mean()),
            markers_found=ids,
            homography_source=source,
            reprojection_rms_mm=rms,
            roi=None if polygon is None else [[round(float(x), 2), round(float(y), 2)] for x, y in polygon],
            rectified=rect,
            ink_mask=mask,
            unobserved_mask=unobserved,
            roi_mask=inside,
        )


def normalize_roi(roi) -> np.ndarray | None:
    """Turn a region given as rectangle or polygon into an N x 2 array of corners (mm).

    Accepts None, 4 numbers ``x_min, y_min, x_max, y_max`` (in any corner order),
    a flat list ``x1, y1, x2, y2, ...`` of at least 3 corners, or a list of
    ``(x, y)`` pairs. Raises ValueError for anything else.
    """
    if roi is None:
        return None
    values = np.asarray(roi, dtype=np.float64)
    if values.size == 0:
        return None
    if not np.all(np.isfinite(values)):
        raise ValueError("region contains values that are not numbers")
    flat = values.ravel()
    if values.ndim == 1 and flat.size == 4:
        x0, x1 = sorted((flat[0], flat[2]))
        y0, y1 = sorted((flat[1], flat[3]))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            raise ValueError("region rectangle has no area")
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if flat.size >= 6 and flat.size % 2 == 0 and (values.ndim == 1 or values.shape[-1] == 2):
        return flat.reshape(-1, 2)
    raise ValueError(
        "region must be x_min, y_min, x_max, y_max or a polygon x1, y1, x2, y2, ... with at least 3 corners"
    )


def roi_mask(polygon: np.ndarray | None, cfg: BoardConfig) -> np.ndarray:
    """Boolean image (rectified size) that is True inside the region."""
    w, h = cfg.canvas_size
    if polygon is None:
        return np.ones((h, w), bool)
    # A board point x lies in the pixel whose index is floor of (canvas coordinate + 0.5).
    pixels = apply_homography(cfg.board_to_canvas, polygon) + 0.5
    image = np.zeros((h, w), np.uint8)
    cv2.fillPoly(image, [np.round(pixels * 16).astype(np.int32)], 1, shift=4)
    inside = image.astype(bool)
    if not inside.any():
        raise ValueError(
            f"region lies outside the drawing area (x {cfg.x_min:g} to {cfg.x_max:g} mm, "
            f"y {cfg.y_min:g} to {cfg.y_max:g} mm)"
        )
    return inside


def undistort(image, camera_matrix, dist_coeffs):
    """Remove lens distortion. Returns the image unchanged without lens data or with all-zero coefficients."""
    if camera_matrix is None or dist_coeffs is None:
        return image
    dist = np.asarray(dist_coeffs, dtype=np.float64).ravel()
    if dist.size == 0 or not np.any(dist):
        return image
    return cv2.undistort(image, np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3), dist)


def draw_debug(result: InspectionResult, cfg: BoardConfig) -> np.ndarray:
    """Rectified image with ink (red), unobserved areas (yellow), circles (green) and boxes (blue)."""
    scale = 2
    view = result.rectified.copy()
    view[result.unobserved_mask] = (0.5 * view[result.unobserved_mask] + (0, 110, 127)).astype(np.uint8)
    view[result.ink_mask] = (0, 0, 255)
    if result.roi is not None:
        # Outside the inspected region: dimmed, because nothing is checked there.
        outside = ~result.roi_mask
        view[outside] = (0.45 * view[outside]).astype(np.uint8)
    view = cv2.resize(view, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if result.roi is not None:
        corners = (apply_homography(cfg.board_to_canvas, result.roi) + 0.5) * scale
        cv2.polylines(view, [np.round(corners).astype(np.int32)], True, (255, 255, 255), 2, cv2.LINE_AA)
    for x, y, r in result.regions:
        u, v = apply_homography(cfg.board_to_canvas, [[x, y]])[0]
        center = (int(round((u + 0.5) * scale)), int(round((v + 0.5) * scale)))
        cv2.circle(view, center, int(round(r * cfg.px_per_mm * scale)), (0, 160, 0), 2, cv2.LINE_AA)
    for x0, y0, x1, y1 in result.boxes:
        (ua, va), (ub, vb) = apply_homography(cfg.board_to_canvas, [[x0, y0], [x1, y1]])
        p0 = (int(round((min(ua, ub) + 0.5) * scale)), int(round((min(va, vb) + 0.5) * scale)))
        p1 = (int(round((max(ua, ub) + 0.5) * scale)), int(round((max(va, vb) + 0.5) * scale)))
        cv2.rectangle(view, p0, p1, (255, 120, 0), 2, cv2.LINE_AA)
    label = (
        f"ink_present={result.ink_present}  boxes={len(result.boxes)}  regions={len(result.regions)}  "
        f"area={result.ink_area_mm2:.0f}mm2  unobserved={100 * result.unobserved_fraction:.1f}%  "
        f"H={result.homography_source}  region={'custom' if result.roi is not None else 'whole area'}"
    )
    bar = np.full((28, view.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, view])


def draw_camera_view(image_bgr: np.ndarray, inspector: WhiteboardInspector) -> np.ndarray:
    """Camera image with what the module sees in it, for setting up the photo pose.

    Green: detected markers with their ids. Cyan: outline of the drawing area,
    from the current markers or, if too few are visible, from the last good
    homography. Magenta: the ``image_ignore_polygons``. Works without a located
    board too, which is exactly when it is needed.
    """
    cfg = inspector.cfg
    view = image_bgr.copy()
    detections = detect_markers(image_bgr, cfg)
    for marker_id, corners in detections.items():
        pts = np.round(corners).astype(np.int32)
        cv2.polylines(view, [pts], True, (0, 200, 0), 2, cv2.LINE_AA)
        cv2.putText(view, str(marker_id), tuple(int(v) for v in pts[0]), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 200, 0), 2, cv2.LINE_AA)
    for polygon in cfg.image_ignore_polygons:
        cv2.polylines(view, [np.round(np.asarray(polygon)).astype(np.int32)], True, (255, 0, 255), 2)

    H, rms = estimate_homography(detections, cfg)
    source = "markers"
    if H is None and inspector.homography is not None:
        H, source = inspector.homography, "cached"
    if H is not None:
        area = [[cfg.x_min, cfg.y_min], [cfg.x_max, cfg.y_min], [cfg.x_max, cfg.y_max], [cfg.x_min, cfg.y_max]]
        outline = apply_homography(np.linalg.inv(H), area)
        cv2.polylines(view, [np.round(outline).astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)
        origin = tuple(int(round(v)) for v in outline[0])
        cv2.circle(view, origin, 6, (255, 200, 0), -1)
        cv2.putText(view, "(x_min, y_min)", (origin[0] + 8, origin[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 200, 0), 1, cv2.LINE_AA)

    missing = sorted(set(cfg.marker_centers_mm) - set(detections))
    label = f"markers found {sorted(detections)}  missing {missing}"
    if H is None:
        label += f"  BOARD NOT LOCATED (need {cfg.min_markers})"
    elif source == "markers":
        label += f"  fit error {rms:.2f} mm"
    else:
        label += "  using CACHED homography"
    bar = np.full((28, view.shape[1], 3), 30, np.uint8)
    cv2.putText(bar, label, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, view])


# --- lens data next to saved images ----------------------------------------
# ros/capture.py stores the camera matrix and distortion coefficients of a
# saved photo in a JSON file of the same name, so the command line scripts
# treat the photo exactly as the ROS node treats the live image.


def save_camera_info(path: str | Path, camera_matrix, dist_coeffs, width: int, height: int) -> None:
    data = {
        "width": int(width),
        "height": int(height),
        "camera_matrix": np.asarray(camera_matrix, dtype=float).reshape(3, 3).tolist(),
        "dist_coeffs": np.asarray(dist_coeffs, dtype=float).ravel().tolist(),
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_camera_info(path: str | Path):
    """Return (camera_matrix, dist_coeffs) from a file written by save_camera_info."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.array(data["camera_matrix"], dtype=np.float64), np.array(data["dist_coeffs"], dtype=np.float64)


def camera_info_for_image(image_path: str | Path):
    """Lens data stored next to ``image_path`` (same name, .json), or (None, None)."""
    sidecar = Path(image_path).with_suffix(".json")
    if sidecar.exists():
        return load_camera_info(sidecar)
    return None, None
