"""Whiteboard camera for DrawBot: is there ink left on the board, and where (board mm)?

All image processing is the camera team's package (camera/whiteboard_camera), unchanged. This file adds:
- where the photo comes from: the RealSense on the wrist (realsense_photo), or, in simulation, a picture rendered
  from the ink the simulated pen left (sim_photo)
- the clean-board photo (reference), kept in logs/
- boxes smaller than MIN_BOX_MM x MIN_BOX_MM are not worth an erase pass and are dropped

Frames: the camera reports millimetres in its whiteboard frame: origin at the top-left corner of marker 0's black
square, x towards marker 1, y down. When the board is touched at the marker corners (Board mode), DrawBot's board
frame is the same frame, so a camera box is a DrawBot board box in mm with no conversion.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]                 # the repository root
sys.path.insert(0, str(CODE / "camera"))
from whiteboard_camera import (RectificationError, WhiteboardInspector, draw_camera_view,  # noqa: E402
                               draw_debug, load_config, undistort)
from whiteboard_camera.rectify import apply_homography, detect_markers, estimate_homography  # noqa: E402

CONFIG = {"real": CODE / "camera" / "board.yaml", "sim": CODE / "camera" / "board_sim.yaml"}
LOGS = Path(__file__).resolve().parents[1] / "logs"
REFERENCE = {"real": LOGS / "camera_reference.png", "sim": LOGS / "camera_reference_sim.png"}
# Marker layout measured by the robot (the 3-point touch at the marker corners) plus the camera (marker 3 and the
# marker size). When present it replaces the ruler positions of camera/board.yaml for the real board.
MEASURED_MARKERS = LOGS / "camera_markers.json"
MAX_LAYOUT_FIT_MM = 3.0   # fitting the touched layout: worse than this, a wrong corner was touched
MIN_BOX_MM = 3.0          # a box smaller than this in BOTH directions is a speck, not worth erasing
MAX_FIT_MM = 4.0          # marker fit error above this: the reported positions are not trustworthy. Markers taped
                          # a few degrees turned give 2-4 mm on their corners while the board positions stay good to
                          # 1-2 mm (the eraser is 40 mm wide with a 25 mm margin), so up to 4 mm is accepted.
FRAME_TOL_MM = 5.0        # touched board size vs marker layout: further off, the camera and robot frames differ
MAX_UNOBSERVED = 0.05     # more of the area hidden or in glare than this: say so


def drop_small_boxes(boxes, min_mm=MIN_BOX_MM):
    """(kept, dropped). A box stays if it is at least min_mm wide OR tall: a thin line (1 x 50 mm) is real ink,
    a 2 x 2 mm speck is not."""
    kept, dropped = [], []
    for b in boxes:
        (kept if b[2] - b[0] >= min_mm or b[3] - b[1] >= min_mm else dropped).append([float(v) for v in b])
    return kept, dropped


def marker_touch_size(cfg):
    """(width, height) mm that DrawBot's 3-point touch should measure when it touches the top-left corners of the
    black squares of markers 0, 1 and 2 (the same numbers board.board_size computes from the touch)."""
    h = cfg.marker_size_mm / 2.0
    p0, p1, p2 = (np.array(cfg.marker_centers_mm[i], float) - h for i in (0, 1, 2))   # y down: top = smaller y
    x = p1 - p0
    width = float(np.linalg.norm(x))
    d = p2 - p0
    return width, float(abs(x[0] * d[1] - x[1] * d[0]) / width)


def frame_mismatch(cfg, board_w, board_h, tol=FRAME_TOL_MM):
    """None when a touched board of this size (mm) is the camera's marker frame, else the reason it isn't.
    The camera's boxes are in its marker frame; DrawBot erases them in the touched board frame. They are the same
    frame only when the board was touched at the marker corners, which gives the marker layout's size."""
    ew, eh = marker_touch_size(cfg)
    if abs(board_w - ew) <= tol and abs(board_h - eh) <= tol:
        return None
    return (f"The saved board is {board_w:.0f} × {board_h:.0f} mm, but touched at the marker corners it would be "
            f"{ew:.0f} × {eh:.0f} mm, so camera boxes would land in the wrong place and the camera check is off. "
            "If you did touch the top-left corners of markers 0, 1 and 2, the markers were moved since their "
            "positions were measured: press **Measure the marker layout** (7 · Camera). Otherwise touch the board "
            "again at those corners (2 · Touch the board) and save it.")


def check_region(cfg, board_w, board_h, area=None):
    """The rectangle the camera checks, board mm: the camera's area, inside the touched board, and inside `area`
    (e.g. the erased area) if given. The robot can only erase on its board."""
    x0, y0, x1, y1 = cfg.x_min, cfg.y_min, cfg.x_max, cfg.y_max
    x0, y0, x1, y1 = max(x0, 0.0), max(y0, 0.0), min(x1, board_w), min(y1, board_h)
    if area is not None:
        x0, y0, x1, y1 = max(x0, area[0]), max(y0, area[1]), min(x1, area[2]), min(y1, area[3])
    return x0, y0, x1, y1


def clip_box(box, board_w, board_h):
    """A box (board mm) cut to the board, so a zig-zag never runs off it (onto a marker or the frame)."""
    x0, y0, x1, y1 = box
    return max(x0, 0.0), max(y0, 0.0), min(x1, board_w), min(y1, board_h)


def marker_turns(img, cfg) -> dict:
    """Degrees each seen marker is turned against the board's x axis (the camera assumes 0: upright markers)."""
    det = detect_markers(img, cfg)
    H, _ = estimate_homography(det, cfg)
    if H is None:
        return {}
    out = {}
    for i, corners in det.items():
        c = apply_homography(H, corners)
        out[i] = float(np.degrees(np.arctan2(c[1, 1] - c[0, 1], c[1, 0] - c[0, 0])))
    return out


def touched_marker_corners(points_mm):
    """Top-left corners of markers 0, 1, 2 in DrawBot's board frame (mm, y down) from the three touched points
    (robot base frame, mm, in board.POINTS order). Marker 0's corner is the origin, marker 1's is on the x axis."""
    from drawing import board
    w, h, off = board.board_size(*points_mm)
    return {0: (0.0, 0.0), 1: (w, 0.0), 2: (w + off, h)}


def fit_marker_layout(img, cfg, tl012):
    """Markers 0, 1, 2 at the touched corners (tl012, board mm): find marker 3 and the marker size that make all four
    seen markers fit one homography. Returns (size_mm, {id: top-left [x, y]}, rms_mm) or raises ValueError."""
    from scipy.optimize import minimize_scalar
    det = detect_markers(img, cfg)
    if not {0, 1, 2, 3} <= set(det):
        raise ValueError(f"all four markers must be in view, seen {sorted(det)}")
    square = lambda x, y, size: [(x, y), (x + size, y), (x + size, y + size), (x, y + size)]   # ArUco order, y down
    img012 = np.vstack([det[i] for i in (0, 1, 2)])

    def fit(size):                       # homography from the three touched markers, if their squares are this big
        brd = np.vstack([square(*tl012[i], size) for i in (0, 1, 2)])
        H, _ = cv2.findHomography(img012, brd, 0)
        return H, apply_homography(H, img012) - brd

    size = float(minimize_scalar(lambda q: float(np.sum(fit(q)[1] ** 2)), bounds=(15.0, 80.0),
                                 method="bounded").x)
    H, res = fit(size)
    c3 = apply_homography(H, det[3])     # marker 3 where these three put it
    x3, y3 = (c3 - np.array(square(0.0, 0.0, size))).mean(axis=0)
    res3 = c3 - np.array(square(x3, y3, size))
    rms = float(np.sqrt(np.mean(np.sum(np.vstack([res, res3]) ** 2, axis=1))))
    return size, {**{i: [float(v) for v in tl012[i]] for i in (0, 1, 2)}, 3: [float(x3), float(y3)]}, rms


def config_with_markers(cfg, size, tls):
    """board.yaml's config with this marker layout, and the camera's area moved with it (the same strip between the
    marker rows as in board.yaml: 20 mm in from the left, 30 mm below the top markers, 28 mm above the bottom)."""
    centers = {i: (x + size / 2, y + size / 2) for i, (x, y) in tls.items()}
    return replace(cfg, marker_size_mm=size, marker_centers_mm=centers,
                   x_min=min(tls[0][0], tls[3][0]) + 20.0, x_max=min(tls[1][0], tls[2][0]),
                   y_min=max(tls[0][1], tls[1][1]) + size + 30.0, y_max=min(tls[2][1], tls[3][1]) - 28.0)


def png(image) -> bytes:
    return cv2.imencode(".png", image)[1].tobytes()


# ---------- where the photo comes from ----------
def realsense_photo(width=1280, height=720, warmup=30):
    """One colour photo from the RealSense: (bgr, camera matrix, distortion). The stream starts here and stops after
    the photo, so the picture is always taken now, with the arm at rest, and the camera is free again afterwards.
    The first frames are thrown away while the auto exposure settles."""
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
    try:
        profile = pipe.start(cfg)
    except RuntimeError as e:
        raise RuntimeError(f"RealSense not available ({e}). Is it on a USB 3 port, and no other program "
                           "(realsense-viewer, the ROS camera driver) using it?") from e
    try:
        for _ in range(warmup):
            frames = pipe.wait_for_frames(5000)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        K = np.array([[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]])
        return np.asanyarray(frames.get_color_frame().get_data()).copy(), K, np.array(i.coeffs, float)
    finally:
        pipe.stop()


def ink_to_board_mm(ink_base_m, T_board_mm, max_off_mm=5.0):
    """Simulated ink dots (robot base frame, m) to DrawBot board mm; dots more than max_off_mm off the board are
    dropped. T_board_mm: DrawBot's board pose (board.frame_from_3_points, mm, z into the board)."""
    if not len(ink_base_m):
        return np.zeros((0, 2))
    p = np.asarray(ink_base_m, float) * 1000.0
    T = np.asarray(T_board_mm, float)
    local = (p - T[:3, 3]) @ T[:3, :3]
    return local[np.abs(local[:, 2]) < max_off_mm, :2]


def sim_photo(cfg, ink_mm, seed=0, width_mm=3.0):
    """A camera picture of the simulated board, rendered with the camera team's synthetic camera (about where the
    real one looks from at the photo pose). ink_mm: (N, 2) ink dots in board mm."""
    from whiteboard_camera.synthetic import Stroke, look_at_camera, render_scene
    strokes, run = [], []
    for p in np.asarray(ink_mm, float):                     # dots 1.5 mm apart -> lines; a gap starts a new one
        if run and np.hypot(*(p - run[-1])) > 4.0:
            strokes.append(run)
            run = []
        run.append(p)
    if run:
        strokes.append(run)
    lines = [Stroke([tuple(q) for q in s] if len(s) > 1 else [tuple(s[0]), (s[0][0] + 0.01, s[0][1])],
                    "black", width_mm) for s in strokes]
    cam = look_at_camera(cfg, distance_mm=720.0, tilt_x_deg=6.0, tilt_y_deg=-8.0, focal_px=928.0)
    return render_scene(cfg, cam, strokes=lines, seed=seed), cam.K, np.zeros(5)


# ---------- what DrawBot asks the camera ----------
class Camera:
    """The camera team's inspector with DrawBot's config and clean-board photo. kind: "real" or "sim"."""

    def __init__(self, kind="real"):
        self.kind = kind
        self.cfg = load_config(CONFIG[kind])
        self.layout_note = "camera/board.yaml (ruler)"
        if kind == "real" and MEASURED_MARKERS.exists():
            m = json.loads(MEASURED_MARKERS.read_text())
            self.cfg = config_with_markers(self.cfg, m["size_mm"], {int(k): v for k, v in m["top_left_mm"].items()})
            self.layout_note = f"measured from the touched board on {m['measured'][:10]}"
        self.reference_path = REFERENCE[kind]
        ref = cv2.imread(str(self.reference_path), cv2.IMREAD_COLOR) if self.reference_path.exists() else None
        if ref is not None and ref.shape[:2] != self.cfg.canvas_size[::-1]:
            ref = None                                     # board.yaml changed since: that photo no longer fits
        self.inspector = WhiteboardInspector(self.cfg, ref)

    @property
    def has_reference(self) -> bool:
        return self.inspector.reference is not None

    def area(self):
        """The drawing area the camera checks, board mm: x_min, y_min, x_max, y_max."""
        c = self.cfg
        return c.x_min, c.y_min, c.x_max, c.y_max

    def locate(self, photo) -> dict:
        """Find the board in a photo. ok when every marker is seen and they fit their measured positions."""
        bgr, K, D = photo
        img = undistort(bgr, K, D)
        view = png(draw_camera_view(img, self.inspector))
        try:
            _, source, rms, ids = self.inspector.locate_board(img)
        except RectificationError as e:
            return dict(ok=False, message=str(e), view=view, markers=[], fit_mm=None)
        missing = sorted(set(self.cfg.marker_centers_mm) - set(ids))
        if source != "markers":
            return dict(ok=False, message=f"only markers {ids} seen, need {self.cfg.min_markers}", view=view,
                        markers=ids, fit_mm=None)
        ok = rms <= MAX_FIT_MM
        msg = (f"markers {ids} found" + (f", {missing} not seen" if missing else "") + f", fit error {rms:.1f} mm"
               + ("" if ok else f" (above {MAX_FIT_MM} mm: check the marker positions in board.yaml)"))
        turned = {i: a for i, a in marker_turns(img, self.cfg).items() if abs(a) >= 2.0}
        if turned and rms > 1.5:
            msg += (". Turned markers: " + ", ".join(f"{i} by {a:+.0f}°" for i, a in sorted(turned.items()))
                    + " (straighten them to lower the fit error)")
        return dict(ok=ok, message=msg, view=view, markers=ids, fit_mm=rms)

    def measure_markers(self, photo, points_mm) -> tuple[bool, str]:
        """Markers 0, 1, 2 where the robot touched their corners, marker 3 and the marker size from this photo.
        Saves logs/camera_markers.json and uses it from now on; the old clean-board photo is dropped (it was
        rectified with the old layout)."""
        bgr, K, D = photo
        img = undistort(bgr, K, D)
        try:
            size, tls, rms = fit_marker_layout(img, load_config(CONFIG[self.kind]), touched_marker_corners(points_mm))
        except ValueError as e:
            return False, str(e)
        if rms > MAX_LAYOUT_FIT_MM:
            return False, (f"the touched corners don't fit the camera picture (fit {rms:.1f} mm): touch the top-left "
                           "corners of markers 0, 1 and 2 again")
        cfg = config_with_markers(self.cfg, size, tls)
        MEASURED_MARKERS.parent.mkdir(parents=True, exist_ok=True)
        MEASURED_MARKERS.write_text(json.dumps({
            "size_mm": round(size, 2), "top_left_mm": {i: [round(c, 1) for c in v] for i, v in tls.items()},
            "fit_mm": round(rms, 2), "measured": datetime.now(timezone.utc).isoformat()}, indent=2))
        self.cfg, self.layout_note = cfg, "measured from the touched board just now"
        self.inspector = WhiteboardInspector(cfg, None)
        self.reference_path.unlink(missing_ok=True)
        x3, y3 = tls[3]
        msg = (f"marker layout measured: marker size {size:.1f} mm, marker 3 at ({x3:.0f}, {y3:.0f}) mm, fit "
               f"{rms:.1f} mm. Saved {MEASURED_MARKERS.name}. Now save the clean board again.")
        if abs(size - 35.0) > 2.0:
            msg += f" The size differs from the 35 mm in board.yaml: check a marker's black square with a ruler."
        return True, msg

    def save_reference(self, photo):
        """Store this photo of the CLEAN board (rectified) and use it from now on. (ok, message)."""
        bgr, K, D = photo
        old, self.inspector.reference = self.inspector.reference, None   # judge the photo without a reference
        try:
            r = self.inspector.inspect(bgr, K, D)
        except (RectificationError, ValueError) as e:
            self.inspector.reference = old
            return False, f"board not found: {e}"
        if r.homography_source != "markers":
            self.inspector.reference = old
            return False, "markers not visible: take the clean-board photo with the board located"
        self.reference_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(self.reference_path), r.rectified)
        self.inspector.reference = r.rectified
        msg = f"saved {self.reference_path.name} and using it now"
        if r.ink_present:
            msg += (f". WARNING: {r.ink_area_mm2:.0f} mm² of ink seen in it: wipe the board and save again, "
                    "or that ink is never found later")
        return True, msg

    def check(self, photo, roi=None) -> dict:
        """Is ink left? roi: only this rectangle (x_min, y_min, x_max, y_max, board mm), e.g. the area that was
        erased; ink outside it is ignored. Returns ok, boxes (to erase), dropped (specks), ink_area_mm2,
        unobserved, message, debug (PNG of the top-down view: ink red, boxes blue)."""
        bgr, K, D = photo
        try:
            r = self.inspector.inspect(bgr, K, D, roi=roi)
        except (RectificationError, ValueError) as e:
            return dict(ok=False, boxes=[], dropped=[], message=str(e),
                        debug=png(draw_camera_view(undistort(bgr, K, D), self.inspector)))
        if r.homography_source != "markers":
            # The camera is on the wrist: a board position from an earlier photo is only right at that same pose.
            return dict(ok=False, boxes=[], dropped=[], message="markers hidden: not every marker in view, "
                        "so the board can't be located. Check the home (camera) pose.", debug=png(draw_debug(r, self.cfg)))
        boxes, dropped = drop_small_boxes(r.boxes)
        msg = (f"{len(boxes)} box(es) to erase" if boxes else "no ink left") + (
            f", {len(dropped)} speck(s) under {MIN_BOX_MM:.0f} x {MIN_BOX_MM:.0f} mm ignored" if dropped else "")
        if r.unobserved_fraction > MAX_UNOBSERVED:
            msg += f". {100 * r.unobserved_fraction:.0f} % of the area was hidden or in glare and not checked"
        return dict(ok=True, boxes=boxes, dropped=dropped, ink_area_mm2=r.ink_area_mm2,
                    unobserved=r.unobserved_fraction, fit_mm=r.reprojection_rms_mm, message=msg,
                    debug=png(draw_debug(r, self.cfg)))
