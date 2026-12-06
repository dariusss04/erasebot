"""EraseBot: draw an SVG on a whiteboard with the Franka FR3, then erase it. No RoboDK, no ROS.

Run on a Linux PC with the real-time kernel (pylibfranka needs Linux), from the repository root:
    streamlit run app/streamlit_app.py

SVG processing is DrawBot's (drawing.backend). The robot runs in its own process (motion.franka).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from drawing import backend, board                                         # noqa: E402
from drawing import camera as cam, erase_loop                              # noqa: E402
from drawing.svg_pipeline import FILL_OUTLINE_WARNING                        # noqa: E402
from drawing.strokes import MARKERS, Placement, Stroke, StrokeList           # noqa: E402
from motion import controller, franka, trajectory                               # noqa: E402

BOARD_FILE = ROOT / "logs" / "board.json"
DRAWN_FILE = ROOT / "logs" / "last_drawing.json"      # board-mm box around the last drawing sent to the robot
MIN_CLEARANCE_MM = 5.0                                # pen tip off the board while erasing, or erasing is refused
SAMPLE_DIR = ROOT / "svg"
SAMPLES = {                                          # label -> (file, preferred width in mm)
    "IMPL, single strokes": ("impl-letters.svg", 160.0),
    "Graded circle, 100 mm": ("circle-100mm.svg", 100.0),
    "Filled circle, 100 mm": ("circle-100mm-filled.svg", 100.0),
    "Robot face, 3 colors": ("robot-face.svg", 140.0),
    "IMPL heart, contains text": ("impl-heart.svg", 150.0),
}
MARKER_IDS = list(MARKERS)
DOT = {"black": "⚫", "green": "🟢", "purple": "🟣", "orange": "🟠"}
FILL_DEFAULTS = backend.FillSettings()

board_component = components.declare_component("drawbot_board", path=str(Path(__file__).parent / "board"))

st.set_page_config(page_title="EraseBot", layout="wide")
st.markdown(
    """<style>
    .block-container { padding-top: 4rem; }
    .db-title { font-size: 2rem; font-weight: 700; margin: 0 0 .2rem 0; line-height: 1.2; }
    .db-title .bot { color: #d12f26; }
    .status { display: inline-block; font-size: .85rem; color: #6a6f76; border: 1px solid #e3e5e8;
              border-radius: 999px; padding: 2px 10px; white-space: nowrap; }
    .stTabs [role="tab"] { padding: 0 1.2rem; }
    .stTabs [role="tab"] p { font-size: 1.15rem; font-weight: 600; }
    </style>""",
    unsafe_allow_html=True,
)

ss = st.session_state
SETTINGS_FILE = Path.home() / ".erasebot-settings.json"   # every setting, so a refresh or restart loses nothing
if "settings_loaded" not in ss:
    try:
        ss.update(json.loads(SETTINGS_FILE.read_text()))
    except (OSError, ValueError):
        pass
    ss.settings_loaded = True
for k, v in {
    "board_w": 400.0, "board_h": 300.0, "margin": 10.0, "spacing": 2.0, "optimize": True, "pen": "black",
    "view": "Artwork", "log": [], "svg_key": None, "place": None, "aspect": 1.0, "last_nonce": None,
    "fill_on": False, "fill_pen": FILL_DEFAULTS.pen_width_mm, "fill_spacing": FILL_DEFAULTS.hatch_spacing_mm,
    "fill_min_seg": FILL_DEFAULTS.min_segment_mm, "fill_min_spacing": FILL_DEFAULTS.min_spacing_mm,
    "fill_mode": FILL_DEFAULTS.mode,
    "robot_ip": "172.16.0.2", "realtime": True, "pen_mm": 130.0, "touch": {}, "use_sim": sys.platform == "darwin",
    "force": 2.5, "v_draw": 50.0, "hover": 20.0, "speed_pct": 10, "jog_mm": 0.0,
    "k_plane": 1000.0, "k_normal": 600.0, "k_rot": 30.0, "force_loop": True, "friction_nm": 0.0,
    # Measured on our tool, 2026-11-30: pen 130 mm beyond the Hand TCP (tape), eraser tilt 60 deg and around 177 deg
    # (Measure from the board), out 105 mm (tape). Along 55 mm is a photo estimate: measure it with the tape.
    "er_tilt": 60.0, "er_along": 55.0, "er_out": 105.0, "er_around": 177.0,
    "er_width": 40.0, "er_overlap": 30, "er_margin": 25.0, "er_force": 6.0, "er_speed": 60.0, "er_passes": 1,
    "er_air": 0.0, "er_override": False, "er_adv": False, "teach_mm": None,
    # Erase pose found by hand on 2026-11-30 (natural for the arm, every joint far from its limits), rad.
    "erase_q": [-0.4197, 1.4925, 1.1417, -2.155, -1.4589, 3.0256, 0.4081], "er_from_pose": True,
    "erase_pose": None,                     # pen tip pose at the erase pose {"pos", "R"}: needed for the safe move
    "bd_deep": 0.0, "bd_right": 0.0, "bd_bottom": 0.0,   # board correction, mm, + = deeper into the board
    **{f"kn{i}": 10.0 for i in range(7)},                              # posture spring per joint, Nm/rad
    **{f"kj{i}": float(k) for i, k in enumerate(franka.K_JOINT)},       # Go home spring per joint, Nm/rad
    "er_x0": 0.0, "er_y0": 0.0, "er_x1": 0.0, "er_y1": 0.0,
    # Camera: home_q = recorded home (also the camera's photo pose), None = Franka's ready pose
    "home_q": None, "er_cam": False, "er_cam_auto": False, "er_cam_step": 2.0, "er_cam_where": "Whole board",
    "dry_run": False,                       # try Go home / Go to erase pose in the simulator first (board as a box)
}.items():
    ss.setdefault(k, v)
# Streamlit forgets a widget's value when the widget is not drawn in a run (another mode). Write them back.
KEEP = ("sample", "board_w", "board_h", "margin", "spacing", "optimize", "view", "fill_on", "fill_pen",
        "fill_spacing", "fill_min_seg", "fill_min_spacing", "fill_mode", "robot_ip", "realtime", "pen_mm", "use_sim",
        "force", "v_draw", "hover", "speed_pct", "jog_mm", "k_plane", "k_normal", "k_rot", "force_loop", "friction_nm", "er_tilt", "er_along", "er_out", "er_around", "er_width",
        "er_overlap", "er_margin", "er_force", "er_speed", "er_passes", "er_air", "er_x0", "er_y0", "er_x1", "er_y1")
KEEP += ("er_adv", "teach_mm", "erase_q", "er_from_pose", "erase_pose", "bd_deep", "bd_right", "bd_bottom") +tuple(f"kn{i}" for i in range(7)) + tuple(f"kj{i}" for i in range(7))
KEEP += ("home_q", "er_cam", "er_cam_auto", "er_cam_step", "dry_run", "er_cam_where")
for k in KEEP:
    if k in ss:
        ss[k] = ss[k]
_settings = {k: ss[k] for k in KEEP if k in ss}
if _settings != ss.get("settings_saved"):
    try:
        SETTINGS_FILE.write_text(json.dumps(_settings, indent=1))
        ss.settings_saved = _settings
    except (OSError, TypeError):
        pass


def log(msg: str) -> None:
    ss.log.insert(0, f"{time.strftime('%H:%M:%S')}  {msg}")


@st.cache_resource
def robot() -> franka.FrankaClient:
    """One robot process for the whole app, kept across reruns and browser tabs."""
    return franka.FrankaClient()


FR = robot()


def saved_board():
    """The last touched board. Its size wins over the hand-set size on every run: an old size field
    left in the browser would otherwise bring the old size back."""
    b = board.load(BOARD_FILE)
    if b:
        ss.board_w, ss.board_h = round(b[1], 1), round(b[2], 1)
    return b


BOARD = saved_board()
CORRECTION_KEYS = ("bd_deep", "bd_right", "bd_bottom")


def board_T():
    """The saved board in the robot frame, with the corrections from Calibration: each touched corner moved along
    the board normal (mm, + = deeper), so the board shifts and tilts. Like the UR5 app's pen offset and tilt fit."""
    z = np.array(BOARD[0], float)[:3, 2]                # into the board
    shift = (ss.bd_deep, ss.bd_deep + ss.bd_right, ss.bd_deep + ss.bd_right + ss.bd_bottom)  # top-left, top-right, bottom-right
    mm = [np.array(BOARD[3]["points_m"][k]) * 1000 + d * z for k, d in zip(board.POINTS, shift)]
    return board.to_robot(board.frame_from_3_points(*mm))


# ---------- header ----------
left, right = st.columns([3, 1], vertical_alignment="center")
left.markdown('<div class="db-title">Erase<span class="bot">Bot</span></div>', unsafe_allow_html=True)
ss.shown_mode = FR.poll()["mode"]
right.markdown(f'<div style="text-align:right"><span class="status">FR3: {ss.shown_mode}</span></div>',
               unsafe_allow_html=True)
# Tabs, not a mode switch: every tab is built on every run, so the layout never changes under a timed card. With a
# switch, an old card's timed rerun could write into the new tab's layout: blank page ("Bad delta path index").
TAB_DRAW, TAB_CAL, TAB_ERASE, TAB_ROBOT = st.tabs(["Draw", "Calibration", "Erase", "Robot"])


def robot_status(where: str) -> dict:
    """For the live cards: their reruns don't redraw the header, so a new robot mode reruns the whole page."""
    s = FR.poll()
    if s["mode"] != ss.shown_mode:
        st.rerun(scope="app")
    if s.get("error"):
        st.error(s["error"])
        if FR.alive():
            st.button("Recover from error", key=f"recover_{where}", on_click=lambda: FR.send("recover"))
    return s


SPEEDS = [10, 25, 50, 100]                           # % of full speed. Start new setups at 10.
TURN_SPEED, JOG_SPEED = 0.5, 0.05                    # rad/s and m/s at 100 %


def speed() -> float:
    return (ss.speed_pct or 10) / 100


def speed_control(where: str):
    """One Speed (%) per tab, all showing and setting the same value (a widget key can be used only once)."""
    key = f"speed_{where}"
    ss[key] = ss.speed_pct
    st.segmented_control("Speed (%)", SPEEDS, key=key, on_change=lambda: ss.update(speed_pct=ss[key] or ss.speed_pct),
                         help="Scales every movement: drawing, travel, "
                         "pen down and up, pressing, acceleration, turning the pen, jogging. Start at 10 %.")


PRESS_SPEED = 0.01        # m/s onto the board, at every Speed %: a fast touchdown is a force spike


def motion_settings() -> dict:
    """trajectory.Motion fields from the UI, in m and m/s. Speed (%) scales every speed and the acceleration,
    so each move keeps its shape and only takes longer."""
    f, full, hover = speed(), trajectory.Motion(), ss.hover / 1000
    return {"v_contact": ss.v_draw / 1000 * f, "v_free": full.v_free * f, "v_press": PRESS_SPEED,
            "accel": full.accel * f, "hover_m": hover, "near_m": min(0.01, hover / 2)}


def gains() -> dict:
    return {"k_normal": ss.k_normal, "k_plane": ss.k_plane, "k_rot": ss.k_rot, "force_loop": ss.force_loop,
            "friction_nm": ss.friction_nm, "k_null": [ss[f"kn{i}"] for i in range(7)]}


def joint_card():
    with st.expander("Joint stiffness, per joint"):
        st.caption("**Posture** (drawing and erasing): a spring per joint that holds the elbow in its start pose "
                   "without moving the tool. Higher keeps the arm from drifting into a twisted pose; too high fights "
                   "the tool springs. **Go home**: the spring that pulls each joint along the way to the ready pose. "
                   "Damping follows as 2√k. Change one joint at a time.")
        for label, key, top in (("Posture (Nm/rad)", "kn", franka.MAX_K_NULL),
                                ("Go home (Nm/rad)", "kj", franka.MAX_K_JOINT)):
            st.markdown(f"**{label}**")
            for i, col in enumerate(st.columns(7)):
                col.number_input(f"J{i + 1}", 0.0, top, step=5.0 if key == "kn" else 50.0, key=f"{key}{i}")
        st.button("Back to the defaults", on_click=lambda: ss.update(
            {**{f"kn{i}": 10.0 for i in range(7)}, **{f"kj{i}": float(k) for i, k in enumerate(franka.K_JOINT)}}))


def gains_card():
    st.toggle("Self-correcting pressure (force loop)", key="force_loop",
              help="Each stroke waits at its start until the tool really presses, then the target moves deeper or "
                   "back until the measured force matches. Corrects a board that is off by a few mm and joint "
                   "friction. Off: pure spring, force = gain into the board x depth.")
    with st.expander("Controller gains (shared by drawing and erasing)"):
        c1, c2, c3 = st.columns(3)
        c1.number_input("Into the board (N/m)", 200.0, 2000.0, step=100.0, key="k_normal",
                        help="Spring across the board. Force = this x depth behind the board, so a stiffer spring "
                             "presses with the same force from a shallower target.")
        c2.number_input("Along the board (N/m)", 200.0, 2000.0, step=100.0, key="k_plane",
                        help="How closely the tip follows the path. Higher: sharper lines, but drag and noise turn "
                             "into bigger torque steps (2000 tripped torque discontinuity before the filter).")
        c3.number_input("Tilt (Nm/rad)", 5.0, 80.0, step=5.0, key="k_rot",
                        help="How hard the tool is held perpendicular to the board. Higher: less tilting under drag.")
        st.number_input("Friction help (Nm)", 0.0, franka.MAX_FRICTION, step=0.25, key="friction_nm",
                        help="Pushes each joint by up to this much in the direction the path moves it, so joint "
                             "friction does not hold the pen back. Start at 0.25 and raise in small steps; too much "
                             "makes the arm run ahead of the path. Wrist joints get half.")
        st.caption(f"With {ss.force:.1f} N into the board, the target sits {ss.force / ss.k_normal * 1000:.1f} mm "
                   "behind the calibrated surface. A board that is off by more than that loses contact. "
                   "Change one gain at a time, in steps of about 1.5x.")


def robot_time(sl: StrokeList) -> float:
    """Planned robot time in s: the same trajectory the robot will follow, plus about 1 s to turn the pen."""
    key = hashlib.sha1(repr([s.points for s in sl.strokes]).encode()).hexdigest()
    return _robot_time(key, tuple(motion_settings().items()), sl)


@st.cache_data(max_entries=32, show_spinner=False)
def _robot_time(key: str, motion: tuple, _sl: StrokeList) -> float:
    t, _, _ = trajectory.build(board.polylines(_sl.strokes), trajectory.Motion(**dict(motion)))
    return float(t[-1]) + 1.0


# ---------- Robot and Calibration cards: connect, gripper, jog, pen, touch 3 corners ----------
def connect():
    ip = "sim" if ss.use_sim else ss.robot_ip
    FR.connect(ip, ss.realtime)
    FR.send("pen", ss.pen_mm)
    log(f"Connecting to {ip}")


def use_sim_corners():
    from motion import simrobot            # needs MuJoCo, which the robot PC may not have
    ss.touch = simrobot.board_corners()
    log("Recorded the simulated board's corners")


@st.fragment(run_every=0.25 if FR.alive() else None)
def live_view():
    """Camera picture of the simulated robot. The real robot has no camera here: look at it."""
    frame = FR.poll().get("frame")
    if frame:
        st.image(frame, caption="Simulation (MuJoCo), live", width="stretch")


HOME_SPEED = 0.3                                     # rad/s peak joint speed at 100 %


def home_args() -> dict:
    """Go home's settings. A recorded home (Robot tab, 3 · Move the pen) replaces Franka's ready pose."""
    args = {"v": HOME_SPEED * speed(), "lift_v": JOG_SPEED * speed(), "k_joint": [ss[f"kj{i}"] for i in range(7)]}
    if ss.home_q:
        args["q_target"] = ss.home_q
    return args


def home_button(key: str, idle: bool):
    target = "recorded home" if ss.home_q else "Franka ready pose"
    st.button(f"Go home ({target})", key=key, disabled=not idle, width="stretch",
              on_click=go_home_checked,
              help="First a dry run in the simulator with the board in it (if on). Then lifts the tool straight away "
                   "from the board, moves across at home height, then turns the joints into "
                   + (f"{np.round(np.degrees(ss.home_q)).astype(int).tolist()}°" if ss.home_q else
                      "[0, −45, 0, −135, 0, 90, 45]°") + " high above the board. The camera takes its photos "
                   "there. Keep a hand on the stop.")


def record_home():
    q = FR.poll().get("q")
    if q is None:
        st.toast("No robot pose yet. Connect first.")
        return
    ss.home_q = [round(v, 4) for v in q]
    log(f"Home recorded (deg): {np.round(np.degrees(q)).astype(int).tolist()}")


def home_pose_controls(idle: bool):
    c1, c2 = st.columns(2)
    c1.button("Record current pose as home", disabled=not idle or FR.poll().get("q") is None, width="stretch",
              on_click=record_home, help="Free drive (or jog) to where the camera sees all four markers and nothing "
                                         "of the arm or tool covers the board, Stop free drive, then Record.")
    c2.button("Use the Franka ready pose", disabled=not ss.home_q, width="stretch",
              on_click=lambda: (ss.update(home_q=None), log("Home: Franka ready pose")))
    st.caption("Home: " + (f"recorded, {np.round(np.degrees(ss.home_q)).astype(int).tolist()}°" if ss.home_q
                           else "Franka ready pose") + ". The camera checks the board from home.")
    dry_run_note()


# ---------- Dry run (motion/dryrun.py): the move in the simulator first, with the board as a box ----------
def dry_run(cmd: str, args: dict):
    """None: go ahead. A text: the move would hit the board or the table, do not send it. The result is kept for
    the cards (ss.dry_msg). Uses the saved board, the pen length and the eraser numbers."""
    if not ss.dry_run or not FR.alive():
        return None
    q = current_q()
    if q is None:
        ss.dry_msg, ss.dry_ok = "Dry run: the robot's joint angles are not known yet. Not moving; try again.", False
        return ss.dry_msg
    try:
        from motion import dryrun                      # MuJoCo and the FR3 model (assets/fetch-fr3-model.sh)
        full = {**args, "v": HOME_SPEED, "lift_v": JOG_SPEED} if cmd == "go_home" else \
            {**args, "v": JOG_SPEED * 2, "turn_speed": TURN_SPEED}   # the same path at full speed: faster to try
        r = dryrun.check(cmd, full, q, board_T() if BOARD else None,
                         (BOARD[1] / 1000, BOARD[2] / 1000) if BOARD else None, ss.pen_mm,
                         franka.eraser_pose(ss.er_tilt, ss.er_along, ss.er_out, ss.er_around))   # same as eraser_T()
    except Exception as e:                                       # no MuJoCo model on this PC, ...
        ss.dry_msg, ss.dry_ok = f"Dry run not possible ({e}). Moving without it.", True
        log(ss.dry_msg)
        return None
    ss.dry_msg, ss.dry_ok = r["message"] + f" ({r['seconds']:.1f} s)", r["ok"]
    log(ss.dry_msg)
    return None if r["ok"] else r["message"]


def current_q(timeout=2.0):
    """The robot's joints, once a real reading is in. Right after a drawing or erasing session the status holds
    zeros for a moment (the session's live status carries no joints), and the dry run must not start from those."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        q = FR.poll().get("q")
        if q is not None and np.all(np.array(q) >= franka.Q_MIN) and np.all(np.array(q) <= franka.Q_MAX):
            return list(q)
        time.sleep(0.05)
    return None


def go_home_checked():
    """Go home after a dry run. Returns the refusal text if the dry run found a collision."""
    args = home_args()
    refused = dry_run("go_home", args)
    if refused:
        return refused
    FR.send("go_home", args)
    log("Going home" + (" (recorded pose)" if ss.home_q else ""))


def dry_run_note():
    st.toggle("Dry run in the simulator before Go home and Go to erase pose", key="dry_run",
              help="The same move on a simulated FR3 that starts at the robot's joints, with the board as a box from "
                   "the 3-point touch, the table, the pen, the eraser pad and the Hand. If anything would touch the "
                   "board or the table, the robot does not move. Takes a few seconds.")
    if ss.get("dry_msg"):
        (st.caption if ss.get("dry_ok") else st.error)(ss.dry_msg)


# ---------- Camera (camera/, the whiteboard_camera package, through drawing/camera.py) ----------
MARKER_TOUCH_TOL_MM = 5.0


def cam_kind() -> str:
    """"sim": the simulated board and a rendered photo; "real": the RealSense and the lab board."""
    return "sim" if (FR.poll().get("connected") == "sim" if FR.alive() else ss.use_sim) else "real"


@st.cache_resource
def _camera(kind: str) -> cam.Camera:
    return cam.Camera(kind)


def cam_camera() -> cam.Camera:
    return _camera(cam_kind())


def camera_frame_problem():
    """None when the saved board is the camera's marker frame (touched at the marker corners), else why not.
    The simulation's board is built in the camera's frame, so it is always fine there."""
    if cam_kind() == "sim" or not BOARD:
        return None
    return cam.frame_mismatch(cam_camera().cfg, BOARD[1], BOARD[2])


def take_photo():
    """A photo from the RealSense, or in simulation one rendered from the ink the simulated pen left."""
    if cam_kind() == "real":
        return cam.realsense_photo()
    t0 = time.time()
    FR.send("ink")                                   # the robot process knows where the simulated ink is
    while FR.poll().get("ink_t", 0.0) < t0:
        if time.time() - t0 > 5.0:
            raise RuntimeError("the simulation did not answer (is it connected?)")
        time.sleep(0.05)
    ink = FR.status.pop("ink", [])
    return cam.sim_photo(cam_camera().cfg, cam.ink_to_board_mm(ink, BOARD[0]) if BOARD else [])


def camera_locate():
    try:
        r = cam_camera().locate(take_photo())
    except Exception as e:                           # no camera, simulation not connected
        ss.cam_msg, ss.cam_ok, ss.cam_view = f"No photo: {e}", False, None
        return
    ss.cam_msg, ss.cam_ok, ss.cam_view = f"Board {'located' if r['ok'] else 'NOT located'}: {r['message']}", \
        r["ok"], r["view"]
    log(ss.cam_msg)


def camera_save_reference():
    try:
        ok, msg = cam_camera().save_reference(take_photo())
    except Exception as e:
        ok, msg = False, f"No photo: {e}"
    ss.cam_msg, ss.cam_ok = f"Clean board: {msg}", ok
    log(ss.cam_msg)


def camera_measure_markers():
    """The saved touch (markers 0, 1, 2) and a photo (marker 3, marker size) give the marker layout."""
    mm = [[c * 1000 for c in BOARD[3]["points_m"][k]] for k in board.POINTS]
    try:
        ok, msg = cam_camera().measure_markers(take_photo(), mm)
    except Exception as e:
        ok, msg = False, f"No photo: {e}"
    ss.cam_msg, ss.cam_ok = f"Marker layout: {msg}", ok
    if ok:
        camera_locate()                                # show the new cyan area and the fit right away
        ss.cam_msg = f"Marker layout: {msg}"
        ss.cam_ok = True
    log(f"Marker layout: {msg}")


@st.fragment(run_every=0.5 if FR.alive() else None)
def camera_card():
    st.subheader("7 · Camera")
    if problem := camera_frame_problem():
        st.error(problem)
    s = FR.poll()
    kind = cam_kind()
    ready = kind == "real" or FR.alive()             # the simulated photo needs the simulation
    at_rest = not FR.alive() or s["mode"] == "idle"
    st.caption("Go home, **Locate the board** (4 green markers), wipe the board, **Save clean board**.",
               help="Board touched at the markers first (2 · Touch the board). If home doesn't see all four markers, "
                    "record a better home (Robot tab, 3 · Move the pen). Fit error must be under "
                    f"{cam.MAX_FIT_MM} mm. Redo when home, the lighting or the tool change.")
    if kind == "real":
        st.button("Measure the marker layout from the saved board", disabled=not ready or not at_rest or not BOARD,
                  width="stretch", type="primary" if camera_frame_problem() else "secondary",
                  on_click=camera_measure_markers,
                  help="After touching markers 0, 1 and 2, from home. Replaces the ruler values in "
                       "camera/board.yaml; save the clean board again afterwards.")
    c1, c2 = st.columns(2)
    c1.button("Locate the board", disabled=not ready or not at_rest, width="stretch", on_click=camera_locate)
    c2.button("Save clean board", disabled=not ready or not at_rest, width="stretch", type="primary",
              on_click=camera_save_reference)
    if ss.get("cam_msg"):
        (st.success if ss.get("cam_ok") else st.error)(ss.cam_msg)
    if ss.get("cam_view"):
        st.image(ss.cam_view, caption="Camera: markers (green), drawing area (cyan)", width="stretch")
    c = cam_camera()
    st.caption(("Simulated camera. " if kind == "sim" else f"RealSense, markers {c.layout_note}. ")
               + ("Clean board saved." if c.has_reference else "No clean board yet."))


@st.fragment(run_every=0.5 if FR.alive() else None)
def jog_card():
    st.subheader("3 · Move the pen")
    s = FR.poll()
    idle = FR.alive() and s["mode"] == "idle"
    st.number_input("Step (mm)", 0.0, franka.MAX_JOG * 1000, step=1.0, key="jog_mm",
                    help="How far one press moves the pen tip. 0 = the buttons do nothing.")
    d = ss.jog_mm / 1000
    idle = idle and d > 0
    rows = [(("+X (away)", [d, 0, 0]), ("+Y (left)", [0, d, 0]), ("+Z (up)", [0, 0, d])),
            (("−X (closer)", [-d, 0, 0]), ("−Y (right)", [0, -d, 0]), ("−Z (down)", [0, 0, -d]))]
    for row in rows:
        for col, (label, delta) in zip(st.columns(3), row):
            col.button(label, key=f"jog_{label}", disabled=not idle, width="stretch",
                       on_click=lambda delta=delta: FR.send("jog", {"delta": delta, "v": JOG_SPEED * speed()}))
    home_button("home_jog", FR.alive() and s["mode"] == "idle")
    home_pose_controls(FR.alive() and s["mode"] in ("idle", "free drive"))
    speed_control("robot")
    st.caption(f"Straight moves of the pen tip in the robot's base frame, {JOG_SPEED * speed() * 1000:.0f} mm/s, "
               "the pen keeps its angle. "
               "Use small steps near the board.")


def record(label: str):
    pos = FR.poll().get("pos")
    if pos is None:
        st.toast("No robot position yet. Connect first.")
        return
    ss.touch[label] = pos
    log(f"Recorded {board.POINTS[label]}: " + ", ".join(f"{c * 1000:.1f}" for c in pos) + " mm")


def save_board():
    board.save(BOARD_FILE, {k: ss.touch[k] for k in board.POINTS}, ss.pen_mm)
    ss.touch = {}
    ss.update(dict.fromkeys(CORRECTION_KEYS, 0.0))  # a new touch: the old corrections were for the old one
    log(f"Board saved to {BOARD_FILE.relative_to(ROOT)}")


def connection_card():
    st.subheader("1 · Connect")
    st.toggle("Simulation (MuJoCo on this computer, no robot)", key="use_sim")
    st.text_input("Robot IP (FCI)", key="robot_ip", disabled=ss.use_sim)
    st.checkbox("Real-time kernel", key="realtime", disabled=ss.use_sim,
                help="Off only for a first test on a PC without the real-time kernel. The robot may then stop more often.")
    c1, c2 = st.columns(2)
    c1.button("Connect", on_click=connect, type="primary", width="stretch")
    c2.button("Disconnect", on_click=FR.close, width="stretch", disabled=not FR.alive())
    st.caption("In Desk: unlock the joints and activate FCI first. The robot then belongs to this app.")
    rt = FR.poll().get("rt")
    if rt:
        (st.success if "NOT" not in rt else st.warning)(f"Robot process: {rt}.")


@st.fragment(run_every=0.5 if FR.alive() else None)
def gripper_card():
    st.subheader("2 · Gripper")
    s = FR.poll()
    idle = FR.alive() and s["mode"] == "idle"
    c0, c1, c2 = st.columns(3)
    c0.button("Home gripper", disabled=not idle, width="stretch", on_click=lambda: FR.send("home"),
              help="Once after the robot is switched on, without a pen: the fingers close fully, then open.")
    c1.button("Open gripper", disabled=not idle, width="stretch", on_click=lambda: FR.send("open"))
    c2.button("Grasp pen", disabled=not idle, type="primary", width="stretch",
              on_click=lambda: FR.send("grasp"))
    g = s.get("gripper")
    st.caption((f"Gripper {g['width_mm']:.1f} mm wide, " + ("holding the pen." if g["grasped"] and g["width_mm"] > 2 else "not holding anything."))
               if g else "Open, hold the pen between the fingers, pointing straight out of the hand, then grasp.")


@st.fragment(run_every=0.5 if FR.alive() else None)
def pen_card():
    st.subheader("1 · Pen")
    idle = FR.alive() and FR.poll()["mode"] == "idle"
    st.number_input("Pen tip beyond the Franka Hand TCP (mm)", 0.0, 200.0, step=1.0, key="pen_mm",
                    help="The Hand's TCP sits between the fingertips. Measure from there to the pen tip.")
    st.button("Send pen length", disabled=not idle, width="stretch",
              on_click=lambda: FR.send("pen", ss.pen_mm))


@st.fragment(run_every=0.5 if FR.alive() else None)
def touch_card():
    st.subheader("2 · Touch the board")
    s = robot_status("touch")
    free = s["mode"] == "free drive"
    c1, c2 = st.columns(2)
    c1.button("Start free drive", disabled=s["mode"] != "idle", type="primary", width="stretch",
              on_click=lambda: FR.send("free_drive"))
    c2.button("Stop free drive", disabled=not free, width="stretch", on_click=FR.halt)
    pos = s.get("pos")
    st.markdown("Pen tip: " + (", ".join(f"{c * 1000:.1f}" for c in pos) + " mm" if pos else "unknown"))
    st.caption("Free drive, put the pen tip on the **top-left corner of each marker's black square**, hold still, Record.",
               help="Markers upright, text on top: marker 0 top-left, 1 top-right, 2 bottom-right. Touching the "
                    "markers makes the robot's board and the camera's board the same.")
    cols = st.columns(3)
    for col, (label, name), marker in zip(cols, board.POINTS.items(), ("marker 0", "marker 1", "marker 2")):
        col.button(f"Record {name}", key=f"rec_{label}", disabled=pos is None, width="stretch",
                   on_click=record, args=(label,))
        p = ss.touch.get(label)
        col.caption(f"{marker} · " + (", ".join(f"{c * 1000:.0f}" for c in p) if p else "not yet"))
    if s.get("connected") == "sim":
        st.button("Simulation: record the board's three corners at once", on_click=use_sim_corners,
                  width="stretch", help="Free drive can't be pushed by hand in the simulation. "
                  "Jogging to each corner works too, but takes long.")
    result_card()                                   # in this card, so a new corner shows without a full rerun


def result_card():
    st.markdown("**Result**")
    if all(k in ss.touch for k in board.POINTS):
        mm = [[c * 1000 for c in ss.touch[k]] for k in board.POINTS]
        try:
            board.frame_from_3_points(*mm)
        except ValueError as e:
            st.error(str(e))
            return
        w, h, off = board.board_size(*mm)
        st.markdown(f"New touch: **{w:.0f} × {h:.0f} mm**")
        if abs(off) > board.SQUARE_WARN_MM:
            st.warning(f"The bottom-right corner is {off:+.0f} mm off a right angle. Check the corners.")
        if FR.poll().get("connected") != "sim":      # the simulation records the board's corners, not markers
            ew, eh = cam.marker_touch_size(cam_camera().cfg)
            if abs(w - ew) > MARKER_TOUCH_TOL_MM or abs(h - eh) > MARKER_TOUCH_TOL_MM:
                st.warning(f"Touched {w:.0f} × {h:.0f} mm, the markers say {ew:.0f} × {eh:.0f} mm. Wrong corner? "
                           "The camera check stays off for this board.")
            else:
                st.caption(f"Matches the camera's marker layout ({ew:.0f} × {eh:.0f} mm).")
        if st.button("Save this board", type="primary", on_click=save_board):   # callback: it resets correction fields
            st.rerun(scope="app")                   # the saved board feeds Draw, Calibration and Erase
    if BOARD:
        _, w, h, data = BOARD
        st.success(f"Saved board: {w:.0f} × {h:.0f} mm, pen {data['pen_mm']:.0f} mm, touched {data['measured'][:16]} UTC.")
    else:
        st.info("No board yet. Touch the three corners.")


BOARD_LIBRARY = Path.home() / "erasebot-boards"   # outside the code folder: copying new code keeps it
ERASER_KEYS = ("er_tilt", "er_along", "er_out", "er_around")


def load_board():
    pick = ss.lib_pick
    data = json.loads(pick.read_text())
    BOARD_FILE.parent.mkdir(parents=True, exist_ok=True)
    BOARD_FILE.write_text(json.dumps(data["board"], indent=2))
    ss.update(data.get("eraser", {}))
    ss.update({k: 0.0 for k in CORRECTION_KEYS} | data.get("correction", {}))
    ss.pen_mm = data["board"]["pen_mm"]
    if FR.alive():
        FR.send("pen", ss.pen_mm)
    log(f"Loaded board {pick.stem}")


def library_card():
    st.subheader("4 · Saved boards")
    st.caption("Board not moved? Load it instead of touching again.",
               help=f"Saves the board, pen length, correction and eraser numbers in {BOARD_LIBRARY}.")
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    name = c1.text_input("Name", value=time.strftime("board-%Y-%m-%d-%H%M"), key="lib_name")
    if c2.button("Save current board", disabled=not BOARD, width="stretch"):
        BOARD_LIBRARY.mkdir(parents=True, exist_ok=True)
        data = {"board": BOARD[3], "eraser": {k: ss[k] for k in ERASER_KEYS},
                "correction": {k: ss[k] for k in CORRECTION_KEYS}}
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name.strip()) or "board"
        (BOARD_LIBRARY / f"{safe}.json").write_text(json.dumps(data, indent=2))
        log(f"Saved board as {safe}")
        st.toast(f"Saved as {safe}")
    saved = sorted(BOARD_LIBRARY.glob("*.json"), reverse=True) if BOARD_LIBRARY.exists() else []
    if saved:
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        c1.selectbox("Saved", saved, format_func=lambda f: f.stem, key="lib_pick")
        c2.button("Load", width="stretch", on_click=load_board)   # a callback: it sets the pen field's value


def correction_card():
    st.subheader("3 · Correct the board")
    st.caption("Line faint somewhere: more mm there. Pressing too hard: fewer. + = deeper.")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Everywhere (mm)", -20.0, 20.0, step=0.5, key="bd_deep", help="Shifts the whole board.")
    c2.number_input("Extra at the right edge (mm)", -20.0, 20.0, step=0.5, key="bd_right",
                    help="Tilts left to right: 0 at the left edge, this much at the right edge.")
    c3.number_input("Extra at the bottom edge (mm)", -20.0, 20.0, step=0.5, key="bd_bottom",
                    help="Tilts top to bottom: 0 at the top edge, this much at the bottom edge.")
    if BOARD and any(ss[k] for k in CORRECTION_KEYS):
        _, w, h, _ = BOARD
        st.caption(f"Tilt left to right {np.degrees(np.arctan(ss.bd_right / w)):+.2f}°, top to bottom "
                   f"{np.degrees(np.arctan(ss.bd_bottom / h)):+.2f}°. Used by drawing, erasing and the eraser teach.")
        st.button("Reset the correction", on_click=lambda: ss.update(dict.fromkeys(CORRECTION_KEYS, 0.0)))


# ---------- Draw: run the drawing on the robot ----------
def start_drawing():
    sl: StrokeList = ss.stroke_list
    FR.send("draw", {"T_board": board_T(), "polylines": board.polylines(sl.strokes),
                     "force": ss.force, **gains(), "motion": motion_settings(),
                     "turn_speed": TURN_SPEED * speed()})
    pl = sl.placement                                # the box around the drawing in the preview
    DRAWN_FILE.parent.mkdir(parents=True, exist_ok=True)
    DRAWN_FILE.write_text(json.dumps({"box_mm": [round(v, 1) for v in (pl.x, pl.y, pl.x + pl.width, pl.y + pl.height)],
                                      "drawn": time.strftime("%Y-%m-%d %H:%M:%S")}))
    log(f"Drawing {len(sl.strokes)} strokes with {ss.force:.1f} N")


@st.fragment(run_every=0.3 if FR.alive() else None)
def run_card(ready: bool, start, verb="Draw", busy="drawing"):
    s = robot_status(busy)
    c1, c2 = st.columns(2)
    c1.button(verb, key=f"go_{busy}", type="primary", width="stretch", on_click=start,
              disabled=not ready or s["mode"] != "idle")
    c2.button("Stop (lifts the tool)", key=f"stop_{busy}", width="stretch", on_click=FR.halt,
              disabled=s["mode"] != busy)
    home_button(f"home_{busy}", FR.alive() and s["mode"] == "idle")
    if s["mode"] == busy:
        st.progress(min(1.0, s.get("progress", 0.0)), text=f"{busy.capitalize()} · force {s.get('force', 0):.1f} N")
    done = s.get("done")
    if done and done.get("drawn_mm") and done.get("id") != ss.get("drawn_rec_id"):
        ss.drawn_rec_id = done["id"]                  # erase where the pen really was, not where it was planned
        DRAWN_FILE.parent.mkdir(parents=True, exist_ok=True)
        DRAWN_FILE.write_text(json.dumps({"box_mm": done["drawn_mm"], "drawn": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "recorded": True}))
        log(f"Recorded the drawn area: {done['drawn_mm']} mm")
    if done:
        mean = f"{done['mean_force']:.1f} N" if done["mean_force"] is not None else "no contact"
        (st.warning if done["stopped"] else st.success)(
            f"{'Stopped' if done['stopped'] else 'Finished'} after {done['duration_s']:.0f} s · mean contact force {mean}")
        if "lost" in done:
            (st.caption if done["lost"] == 0 and done["worst_ms"] < 0.7 else st.warning)(
                f"Timing: {done['lost']} ticks lost, slowest tick {done['worst_ms']:.2f} ms of the 1 ms budget."
                + ("" if done["lost"] == 0 and done["worst_ms"] < 0.7 else
                   " The PC answered late: that causes random torque_discontinuity and velocity errors. Close other "
                   "programs, check the CPU governor (performance) and the real-time line under Connect."))
        h = done.get("height")
        if h:
            st.markdown(f"While pressing, the tip was **{h['min']:+.1f} to {h['max']:+.1f} mm** from the calibrated "
                        f"board surface (target {h['target']:+.1f} mm, minus = behind it); tilt off by up to "
                        f"**{h['tilt_deg']:.1f}°**."
                        + (f" The force loop pushed up to **{h['extra_mm']:+.1f} mm** deeper than the spring target."
                           if h.get("extra_mm") is not None else ""))
            st.caption("Drawing well, the tip reads about 0 (the board stops it before the target). Where the line "
                       "was lost: tip below 0 means the real board is lower there than calibrated, recalibrate. Tip "
                       "above 0 means the spring did not push it down, raise the force or the gain into the board. "
                       "Big tilt: raise the tilt gain.")
        st.line_chart({"force (N)": done["force"], **({"tip height (mm)": done["tip_mm"]} if "tip_mm" in done else {})},
                      x_label="time (20 ms steps)", height=220)


def draw_robot_section(sl: StrokeList):
    """Bottom of the Draw tab: settings, checks, Draw / Stop and the force chart, next to the live view."""
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Draw on the robot")
        c1, c2, c3 = st.columns(3)
        c1.number_input("Pen force (N)", 0.5, 10.0, step=0.5, key="force",
                        help=f"The target sits force / {ss.k_normal:.0f} N/m behind the board surface.")
        c2.number_input("Drawing speed at 100 % (mm/s)", 5.0, 150.0, step=5.0, key="v_draw")
        c3.number_input("Lift (mm)", 5.0, 100.0, step=5.0, key="hover", help="Pen-up height between strokes.")
        speed_control("draw")
        f = speed()
        st.caption(f"At {ss.speed_pct or 10} %: drawing {ss.v_draw * f:.0f} mm/s, travel "
                   f"{trajectory.Motion().v_free * f * 1000:.0f} mm/s, pressing {PRESS_SPEED * 1000:.0f} mm/s. "
                   "Controller gains: Robot tab.")
        checks = {"Robot connected (Robot tab)": FR.alive(), "Board touched and saved (Calibration tab)": BOARD is not None,
                  "Drawing ready": bool(sl.strokes),
                  "Drawing size matches the board": bool(BOARD and abs(sl.board_width - BOARD[1]) < 1
                                                         and abs(sl.board_height - BOARD[2]) < 1)}
        for name, ok in checks.items():
            st.markdown(f"{'✅' if ok else '⬜'} {name}")
        if sl.strokes:
            st.caption(f"{len(sl.strokes)} strokes with the {ss.pen} pen. Robot time about {robot_time(sl):.0f} s.")
            x0, y0, x1, y1 = cam_camera().area()
            pl = sl.placement
            if pl.x < x0 or pl.y < y0 or pl.x + pl.width > x1 or pl.y + pl.height > y1:
                st.warning(f"Part of the drawing lies outside the area the camera checks (x {x0:.0f} to {x1:.0f}, "
                           f"y {y0:.0f} to {y1:.0f} mm, between the markers): ink there is never found, and near "
                           "a marker the pen may draw on it. Move it in the drawing preview above.")
        run_card(all(checks.values()), start_drawing)
    with b:
        live_view()


# ---------- Erase mode: wipe the last drawing's box with the tool's erase end ----------
def eraser_T():
    return franka.eraser_pose(ss.er_tilt, ss.er_along, ss.er_out, ss.er_around)


def last_drawing():
    try:
        return json.loads(DRAWN_FILE.read_text())
    except (OSError, ValueError):
        return None


def use_last_drawing():
    d = last_drawing()
    if d:
        ss.er_x0, ss.er_y0, ss.er_x1, ss.er_y1 = d["box_mm"]


def erase_polylines():
    """The zig-zag over the box plus margin, lanes along x, in board m (y flipped like board.polylines)."""
    return erase_polylines_for([(ss.er_x0, ss.er_y0, ss.er_x1, ss.er_y1)])


def erase_polylines_for(boxes, clip=False):
    """The same zig-zag over each box (board mm, e.g. the camera's boxes), each plus the margin. One polyline per
    box and pass: the tool lifts and moves across between them, so the board between two boxes is not wiped.
    clip: keep box plus margin on the saved board (camera boxes near the edge must not run onto the markers)."""
    m, out = ss.er_margin, []
    for x0, y0, x1, y1 in boxes:
        x0, y0, x1, y1 = x0 - m, y0 - m, x1 + m, y1 + m
        if clip and BOARD:
            x0, y0, x1, y1 = cam.clip_box((x0, y0, x1, y1), BOARD[1], BOARD[2])
        pts = trajectory.zigzag(x0, y0, x1, y1, ss.er_width, ss.er_overlap / 100, there_and_back=True)
        out.append(np.column_stack([pts[:, 0], -pts[:, 1]]) / 1000.0)
    return out * int(ss.er_passes)


ERASE_PRESSURE = {"Light": 4.0, "Normal": 6.0, "Firm": 10.0}   # N
ERASE_SPEED = {"Slow": 30.0, "Normal": 60.0, "Fast": 100.0}     # mm/s


def erase_motion() -> dict:
    return {**motion_settings(), "v_contact": ss.er_speed / 1000}   # its own speed, not scaled by Speed %


POSE_TOLERANCE_DEG = 3.0                             # "at the erase pose" when every joint is this close


POS_TOLERANCE_MM = 10.0
JOINT_TOLERANCE_DEG = 15.0                           # another elbow at the same tool pose has less room to erase


def go_to_erase_pose():
    """Up, across at a safe height, straight down: never a joint-space swing near the board (that hit the table).
    First the dry run; returns its refusal text if the move would hit something (the camera loop stops on it)."""
    p = ss.erase_pose
    args = {"pos": p["pos"], "R": p["R"], "q_rest": ss.erase_q, "v": JOG_SPEED * 2 * speed(),
            "turn_speed": TURN_SPEED * speed()}
    refused = dry_run("go_pose", args)
    if refused:
        return refused
    FR.send("go_pose", args)
    log("Going to the erase pose: up, across, down")


def record_erase_pose():
    s = FR.poll()
    if s.get("q") is None or s.get("pos") is None or s.get("R") is None:
        st.toast("No robot pose yet. Connect first.")
        return
    ss.erase_q = [round(v, 4) for v in s["q"]]
    ss.erase_pose = {"pos": list(s["pos"]), "R": [list(r) for r in s["R"]]}
    log(f"Erase pose recorded (deg): {np.round(np.degrees(s['q'])).astype(int).tolist()}")


def at_erase_pose() -> bool:
    s, p = FR.poll(), ss.erase_pose
    if not p or s.get("pos") is None or s.get("R") is None:
        return False
    off_mm = np.linalg.norm(np.array(s["pos"]) - p["pos"]) * 1000
    off_deg = np.degrees(np.linalg.norm(controller.orientation_error(np.array(p["R"]), np.array(s["R"]))))
    joints_ok = np.degrees(np.abs(np.array(s.get("q", ss.erase_q)) - ss.erase_q)).max() < JOINT_TOLERANCE_DEG
    return off_mm < POS_TOLERANCE_MM and off_deg < POSE_TOLERANCE_DEG and joints_ok   # same tool pose AND same elbow


def erase_job(polylines, force) -> dict:
    return {"T_board": board_T(), "polylines": polylines, "force": force,
            **gains(), "motion": erase_motion(), "turn_speed": TURN_SPEED * speed(),
            "ee": eraser_T().tolist(), "mode": "erasing", "air_m": ss.er_air / 1000,
            "approach": not ss.er_from_pose}


def start_erasing():
    FR.send("draw", erase_job(erase_polylines(), ss.er_force))
    log(f"Erasing {ss.er_x1 - ss.er_x0:.0f} × {ss.er_y1 - ss.er_y0:.0f} mm with {ss.er_force:.1f} N"
        + (f", {ss.er_air:.0f} mm in the air" if ss.er_air else ""))
    if ss.er_cam and not camera_frame_problem():     # then home, camera, erase what is left (camera_check_card)
        ss.cam_loop = new_erase_loop("erase")


# ---------- Camera check after erasing (drawing/erase_loop.py runs the steps, this card shows them) ----------
def erase_area_mm():
    """The area being erased (drawing box plus margin), board mm; the camera checks only this."""
    m = ss.er_margin
    return (ss.er_x0 - m, ss.er_y0 - m, ss.er_x1 + m, ss.er_y1 + m)


def camera_region():
    """What the camera checks, board mm: the whole board it sees, or only the erased area (Erase tab setting)."""
    area = erase_area_mm() if ss.er_cam_where == "Erased area only" else None
    return cam.check_region(cam_camera().cfg, BOARD[1], BOARD[2], area)


def camera_check() -> dict:
    """Photo at home, then the camera's answer for the board or the erase area (camera.Camera.check)."""
    if problem := camera_frame_problem():
        return {"ok": False, "boxes": [], "dropped": [], "message": problem}
    try:
        photo = take_photo()
    except Exception as e:
        return {"ok": False, "boxes": [], "dropped": [], "message": f"no photo: {e}"}
    r = cam_camera().check(photo, roi=camera_region())
    ss.cam_check = r                                 # for the card: the picture and the boxes
    return r


def new_erase_loop(first: str) -> erase_loop.EraseLoop:
    """first "erase": the area's erase was just sent. "check": go home and look first."""
    def erase(boxes, force):
        FR.send("draw", erase_job(erase_polylines_for(boxes, clip=True), force))
        log(f"Erasing {len(boxes)} box(es) the camera found, with {force:.1f} N")

    def home():
        return go_home_checked()                     # a refusal text ends the loop

    ss.cam_check = None
    return erase_loop.EraseLoop(auto=ss.er_cam_auto, step_n=ss.er_cam_step, force=ss.er_force,
                                max_force=franka.MAX_FORCE, home=home, erase=erase, check=camera_check,
                                to_erase_pose=go_to_erase_pose if ss.er_from_pose else None, first=first)


@st.fragment(run_every=0.5 if FR.alive() else None)
def camera_check_card(area_ok: bool):
    st.subheader("Camera check after erasing")
    s = FR.poll()
    loop = ss.get("cam_loop")
    busy = loop is not None and loop.active
    problem = camera_frame_problem()
    if problem:
        st.error(problem)
    st.toggle("After erasing, go home and check with the camera", key="er_cam", disabled=busy or bool(problem),
              help="Home is the camera's photo pose (Robot tab, 3 · Move the pen). Boxes smaller than "
                   f"{cam.MIN_BOX_MM:.0f} × {cam.MIN_BOX_MM:.0f} mm are ignored.")
    st.segmented_control("Check", ["Whole board", "Erased area only"], key="er_cam_where", disabled=busy,
                         help="Whole board: everything the camera sees inside the saved board (ink anywhere is "
                              "found and erased). Erased area only: just the area above plus its margin.")
    c1, c2 = st.columns(2)
    c1.segmented_control("If ink is left", ["Ask me", "Auto"], key="er_cam_pick", disabled=busy,
                         default="Auto" if ss.er_cam_auto else "Ask me",
                         on_change=lambda: ss.update(er_cam_auto=ss.er_cam_pick == "Auto"))
    c2.number_input("Force increase per round (N)", 0.0, 10.0, step=0.5, key="er_cam_step", disabled=busy,
                    help="Each extra round presses this much harder (at most "
                         f"{franka.MAX_FORCE:.0f} N). Ask me: suggested, you can change it.")
    st.caption(f"At most {erase_loop.MAX_ROUNDS} extra rounds, then it stops and shows what is left. "
               + ("" if cam_camera().has_reference else "No clean-board photo yet: Calibration tab, 7 · Camera, Save "
                  "clean board (without it, wide smudges are missed)."))
    st.button("Check now: go home and look", disabled=busy or bool(problem) or not BOARD or s["mode"] != "idle"
              or (not area_ok and ss.er_cam_where == "Erased area only"),
              on_click=lambda: ss.update(cam_loop=new_erase_loop("check")),
              help="Without erasing first. What it finds is then erased the same way.")
    if loop is None:
        return
    loop.tick(s)
    (st.info if loop.active else st.success if loop.stage == "clean" else st.warning)(
        f"**{erase_loop.TEXT[loop.stage]}**" + (f" · extra round {loop.round} of {loop.rounds}" if loop.round else "")
        + (f" · {loop.message}" if loop.message and not loop.active else ""))
    if loop.stage == "asking":
        r = loop.result
        st.markdown("The camera found ink left in: " + ", ".join(
            f"x {b[0]:.0f}–{b[2]:.0f}, y {b[1]:.0f}–{b[3]:.0f} mm" for b in r["boxes"])
            + ". Press harder and erase these boxes?")
        f = st.number_input("Erase force for this round (N)", 0.5, franka.MAX_FORCE, value=loop.suggested,
                            step=0.5, key=f"er_cam_force_{loop.round}")
        c1, c2 = st.columns(2)
        c1.button(f"Erase {len(r['boxes'])} box(es) with {f:.1f} N", type="primary", width="stretch",
                  on_click=loop.approve, args=(f,))
        c2.button("Leave it", width="stretch", on_click=loop.decline)
    elif loop.active:
        st.button("Stop the camera check", on_click=lambda: (loop.cancel(), FR.halt()),
                  help="Ends the loop and stops the robot's current move (lifts the tool if erasing).")
    r = ss.get("cam_check")
    if r and r.get("debug"):
        st.image(r["debug"], caption="Last check: ink red, boxes to erase blue, the bright rectangle is what was "
                 "checked (top-down view of the board)",
                 width="stretch")
    with st.expander("Steps so far", expanded=False):
        for line in loop.history:
            st.markdown(f"- {line}")


TEACH_ARM = 40.0                                     # mm, half length of the teach cross: its ends show around the pad


def draw_teach_cross():
    """The pen draws a cross in the middle of the erase area (or of the board). The pad is then taught on it."""
    area_ok = ss.er_x1 > ss.er_x0 and ss.er_y1 > ss.er_y0
    cx, cy = (((ss.er_x0 + ss.er_x1) / 2, (ss.er_y0 + ss.er_y1) / 2) if area_ok else (BOARD[1] / 2, BOARD[2] / 2))
    a = TEACH_ARM
    lines = [np.array([[cx - a, cy], [cx + a, cy]]), np.array([[cx, cy - a], [cx, cy + a]])]
    FR.send("draw", {"T_board": board_T(), "polylines": [np.column_stack([l[:, 0], -l[:, 1]]) / 1000
                                                                          for l in lines],
                     "force": ss.force, **gains(), "motion": motion_settings(), "turn_speed": TURN_SPEED * speed(),
                     "mode": "teaching"})                # not "drawing": the cross must not replace the erase area
    ss.teach_mm = [round(cx, 1), round(cy, 1)]
    log(f"Drawing the teach cross at {cx:.0f}, {cy:.0f} mm")


def drawing_centre():
    d = last_drawing()
    if not d:
        return None
    x0, y0, x1, y1 = d["box_mm"]
    return (x0 + x1) / 2, (y0 + y1) / 2


def teach_on_drawing():
    """The pad lies flat in the middle of the last drawing (a circle's centre): teach the eraser there."""
    measure_eraser(drawing_centre())


def pad_on_board(s):
    """Where the robot computes the pad centre right now, from the pen pose and the eraser numbers: board mm."""
    T, R, pos = board_T(), np.array(s["R"]), np.array(s["pos"])
    pad = pos - R[:, 2] * ss.pen_mm / 1000 + R @ eraser_T()[:3, 3]
    b = T[:3, :3].T @ (pad - T[:3, 3])
    return b[0] * 1000, -b[1] * 1000, b[2] * 1000


def measure_eraser(at_mm=None):
    s = FR.poll()
    if s.get("pos") is None or s.get("R") is None or not BOARD:
        st.toast("Needs a connected robot and a saved board.")
        return
    R, pos, T = np.array(s["R"]), np.array(s["pos"]), board_T()
    at_mm = at_mm or ss.teach_mm
    if at_mm:                                        # pad centred on a known point: all four numbers, no ruler
        x, y = at_mm
        point = T[:3, 3] + T[:3, :3] @ np.array([x / 1000, -y / 1000, 0.0])
        tilt, along, out, around = franka.teach_eraser(R, pos, T, ss.pen_mm, point)
        ss.er_out = round(out, 1)
    else:                                            # pad anywhere on the board: "out" from the ruler
        tilt, along, around = franka.measure_eraser(R, pos, T, ss.pen_mm, ss.er_out)
    ss.er_tilt, ss.er_along, ss.er_around = round(tilt, 1), round(along, 1), round(around, 1)
    log(f"Eraser measured: tilt {tilt:.1f} deg, along {along:.1f} mm, out {ss.er_out:.1f} mm, around {around:.1f} deg")


@st.fragment(run_every=0.5 if FR.alive() else None)
def eraser_measure_card():
    """Fields and buttons in one fragment: a measurement written to the fields from outside it would be overwritten
    by the browser's old field values on the next full rerun."""
    c1, c2, c3, c4 = st.columns(4)
    c1.number_input("Tilt (deg)", 0.0, 89.0, step=1.0, key="er_tilt",
                    help="Angle between the pen axis and the eraser axis.")
    c2.number_input("Along the pen (mm)", -100.0, 300.0, step=1.0, key="er_along",
                    help="From the Hand TCP (between the fingertips) down the pen axis to the level of the "
                         "eraser face centre.")
    c3.number_input("Out from the pen (mm)", 0.0, 300.0, step=1.0, key="er_out",
                    help="Perpendicular distance from the pen's centre line to the eraser face centre. Ruler.")
    c4.number_input("Around the pen (deg)", -180.0, 180.0, step=5.0, key="er_around",
                    help="Which side the eraser points to, from the Hand's x axis. Measured by the button.")
    s = robot_status("eraser")
    free = s["mode"] == "free drive"
    st.caption("**Teach:** draw the cross, free drive, pad flat on the cross, Measure, stop.")
    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    c1.button("Draw teach cross", disabled=s["mode"] != "idle" or not BOARD, width="stretch",
              on_click=draw_teach_cross)
    if ss.teach_mm:
        c2.caption(f"Cross at x {ss.teach_mm[0]:.0f}, y {ss.teach_mm[1]:.0f} mm.")
        c2.button("Forget the cross", on_click=lambda: ss.update(teach_mm=None),
                  help="Measure then keeps the typed 'out' (ruler) and finds the other three.")
    else:
        c2.caption("No cross yet: 'out' must come from a ruler.")
    c1, c2, c3 = st.columns(3)
    c1.button("Start free drive", key="er_free", disabled=s["mode"] != "idle", width="stretch",
              on_click=lambda: FR.send("free_drive"))
    c2.button("Measure from the board", type="primary", disabled=not free or not BOARD, width="stretch",
              on_click=measure_eraser)       # on_click passes no arguments: teach on the cross, or the ruler
    c3.button("Stop free drive", key="er_stop_free", disabled=not free, width="stretch", on_click=FR.halt)
    clearance = franka.pen_clearance_mm(eraser_T(), ss.pen_mm)
    (st.error if clearance < MIN_CLEARANCE_MM else st.caption)(
        f"Pen tip {clearance:.0f} mm off the board while the eraser lies flat (pen {ss.pen_mm:.0f} mm).")
    robot_pen = s.get("pen_mm")
    if robot_pen is not None and abs(robot_pen - ss.pen_mm) > 0.5:
        st.warning(f"Robot pen {robot_pen:.0f} mm, field {ss.pen_mm:.0f} mm. Press Send pen length (1 · Pen).")
    st.caption("**Check:** free drive, pad flat on the middle of the last drawing. The difference should be near 0.")
    centre = drawing_centre()
    if BOARD and s.get("pos") is not None and s.get("R") is not None:
        px, py, pz = pad_on_board(s)
        line = f"Pad x **{px:.0f}**, y **{py:.0f}** mm, {pz:.0f} mm up."
        if centre:
            line += f" Off the drawing's centre by **{px - centre[0]:+.0f}, {py - centre[1]:+.0f} mm**."
        st.info(line)
    st.button("Pad is on the drawing's centre: correct the eraser numbers", type="primary",
              disabled=not free or not centre or not BOARD, width="stretch", on_click=teach_on_drawing)
    if (clearance >= MIN_CLEARANCE_MM) != ss.get("er_clear_ok"):
        st.rerun(scope="app")                       # the check list and the Erase button outside need the new value


@st.fragment(run_every=0.5 if FR.alive() else None)
def erase_pose_card():
    st.subheader("6 · Erase pose")
    st.caption("Free drive the pad flat, 2 to 3 cm above the board, stop, Record.",
               help="Go to erase pose moves straight up, across at a safe height, then straight down.")
    s = FR.poll()
    if ss.erase_pose:
        st.caption(f"Recorded (deg): {np.round(np.degrees(ss.erase_q)).astype(int).tolist()}")
    else:
        st.warning("No erase pose recorded yet.")
    c1, c2 = st.columns(2)
    c1.button("Record current pose as erase pose", disabled=s.get("q") is None, type="primary", width="stretch",
              on_click=record_erase_pose)
    c2.button("Go to erase pose", key="go_pose_cal", disabled=not (FR.alive() and s["mode"] == "idle")
              or not ss.erase_pose, width="stretch", on_click=go_to_erase_pose)


clearance = franka.pen_clearance_mm(eraser_T(), ss.pen_mm)
ss.er_clear_ok = clearance >= MIN_CLEARANCE_MM      # the eraser card reruns the page when this changes

with TAB_CAL:
    a, b = st.columns(2, gap="large")
    with a:
        pen_card()
        touch_card()
        correction_card()
        library_card()
    with b:
        live_view()
        st.subheader("5 · Eraser")
        eraser_measure_card()
        erase_pose_card()
        camera_card()

with TAB_ROBOT:
    a, b = st.columns(2, gap="large")
    with a:
        connection_card()
        gripper_card()
        jog_card()
    with b:
        live_view()
        st.subheader("4 · Controller")
        gains_card()
        joint_card()
        with st.expander("Log"):
            st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)

with TAB_ERASE:
    d = last_drawing()
    if d and ss.get("er_drawn") != d["drawn"]:      # a new drawing was sent: erase that one
        use_last_drawing()
        ss.er_drawn = d["drawn"]
    area_ok = ss.er_x1 > ss.er_x0 and ss.er_y1 > ss.er_y0
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Erase the last drawing")
        st.caption("The erase end wipes the box around the last drawing (the box from the preview): each lane "
                   "left to right and back, then one lane lower, with overlap. It never traces the drawing itself.")
        m = ss.er_margin
        if area_ok:
            src = ("recorded from the pen tip while drawing" if d and d.get("recorded") else "from the preview")
            st.markdown(f"Area: x **{ss.er_x0 - m:.0f} to {ss.er_x1 + m:.0f} mm**, y **{ss.er_y0 - m:.0f} to "
                        f"{ss.er_y1 + m:.0f} mm**" + (f" ({src}, {d['drawn'][11:16]}, plus {m:.0f} mm margin)" if d else ""))
        else:
            st.info("Draw something first (Draw tab), or set the area under Advanced.")
        c1, c2 = st.columns(2)
        with c1:
            st.segmented_control("Pressure", list(ERASE_PRESSURE), key="er_pressure",
                                 on_change=lambda: ss.update(er_force=ERASE_PRESSURE[ss.er_pressure])
                                 if ss.er_pressure else None)
            st.number_input("Erase force (N)", 0.5, franka.MAX_FORCE, step=0.5, key="er_force",
                            help="How hard the eraser presses. With the force loop on (Advanced), this is the measured "
                                 "force it aims for. Above about 5 N the spring gets stiffer by itself, so the target "
                                 "never sits more than 8 mm behind the board.")
        with c2:
            st.segmented_control("Erase speed", list(ERASE_SPEED), key="er_speed_pick",
                                 on_change=lambda: ss.update(er_speed=ERASE_SPEED[ss.er_speed_pick])
                                 if ss.er_speed_pick else None)
            st.number_input("Erase speed (mm/s)", 5.0, 150.0, step=5.0, key="er_speed",
                            help="Along the lanes, while pressing. Independent of Speed (%), which scales the moves "
                                 "in the air.")
        speed_control("erase")
        st.toggle("Erase from the erase pose: keep its angle and posture", key="er_from_pose",
                  help="The robot first goes to the erase pose, then erases from there without turning the tool and "
                       "holds that posture. Off: it turns onto the eraser on its own (old way).")
        if ss.er_from_pose:
            if not ss.erase_pose:
                st.warning("No erase pose yet: record it once in the Calibration tab (6 · Erase pose).")
            idle = FR.alive() and FR.poll().get("mode") == "idle"
            st.button("Go to erase pose", key="go_pose_erase", disabled=not idle or not ss.erase_pose,
                      width="stretch", on_click=go_to_erase_pose,
                      help="Straight up, across at a safe height, then straight down.")
        if clearance < MIN_CLEARANCE_MM:
            st.error(f"The pen tip would hit the board while erasing ({clearance:.0f} mm clearance). Check the eraser "
                     "numbers in the Calibration tab.")
        if clearance < MIN_CLEARANCE_MM:
            st.checkbox("Erase anyway: I checked that the pen tip stays off the board", key="er_override")
        at_pose = ss.er_from_pose and at_erase_pose()
        if ss.er_from_pose and not at_pose:
            st.checkbox("Erase anyway: I checked that the arm is at the erase pose", key="er_pose_override")
        checks = {"Robot connected": FR.alive(), "Board touched and saved": BOARD is not None, "Area set": area_ok,
                  "Pen tip clear of the board": clearance >= MIN_CLEARANCE_MM or ss.er_override,
                  **({"At the erase pose (Go to erase pose)": at_pose or ss.get("er_pose_override", False)}
                     if ss.er_from_pose else {})}
        for name, ok in checks.items():
            st.markdown(f"{'✅' if ok else '⬜'} {name}")
        if area_ok:
            pl = erase_polylines()
            t, _, _ = trajectory.build(pl, trajectory.Motion(**erase_motion()))
            st.caption(f"{len(pl[0]) // 3} lanes there and back, {int(ss.er_passes)} pass(es), robot time about {t[-1] + 1:.0f} s "
                       "plus turning onto the erase end.")
        if BOARD and area_ok and (ss.er_x0 - m < 0 or ss.er_y0 - m < 0 or ss.er_x1 + m > BOARD[1]
                                  or ss.er_y1 + m > BOARD[2]):
            st.warning("The area with its margin reaches past the saved board.")
        run_card(all(checks.values()), start_erasing, "Erase", "erasing")
        camera_check_card(area_ok)

        if st.toggle("Show advanced settings: area, zig-zag, air test", key="er_adv"):
            st.markdown("**Area** (filled from each new drawing)")
            c1, c2, c3, c4 = st.columns(4)
            c1.number_input("x min (mm)", step=1.0, key="er_x0")
            c2.number_input("y min (mm)", step=1.0, key="er_y0")
            c3.number_input("x max (mm)", step=1.0, key="er_x1")
            c4.number_input("y max (mm)", step=1.0, key="er_y1")
            c1, c2 = st.columns(2)
            c1.button("Use the last drawing", on_click=use_last_drawing, disabled=d is None, width="stretch")
            c2.number_input("Margin around it (mm)", 0.0, 100.0, step=5.0, key="er_margin")

            st.markdown("**Zig-zag**")
            c1, c2, c3 = st.columns(3)
            c1.number_input("Eraser width (mm)", 5.0, 200.0, step=1.0, key="er_width", help="Lane width.")
            c2.number_input("Lane overlap (%)", 0, 80, step=5, key="er_overlap")
            c3.number_input("Passes", 1, 5, step=1, key="er_passes", help="Repeat the whole zig-zag.")
            c2.number_input("Air test (mm above)", 0.0, 50.0, step=5.0, key="er_air",
                            help="Above 0: the same motion that far above the board, no contact.")
    with b:
        live_view()


# ---------- Draw tab (DrawBot's SVG page, single pen), the default ----------
def clamp(p: dict) -> dict:
    W, H, ar = ss.board_w, ss.board_h, ss.aspect
    p["w"] = min(max(p["w"], 5.0), W, H / ar)
    p["x"] = min(max(p["x"], 0.0), W - p["w"])
    p["y"] = min(max(p["y"], 0.0), H - p["w"] * ar)
    return p


def centered(w: float) -> dict:
    return clamp({"x": (ss.board_w - w) / 2, "y": (ss.board_h - w * ss.aspect) / 2, "w": w})


def fit_width() -> float:
    m = ss.margin
    return min(ss.board_w - 2 * m, (ss.board_h - 2 * m) / ss.aspect)


def default_place(pref: float | None) -> dict:
    fw = fit_width()
    return centered(pref if pref and pref <= fw else fw * 0.6)


def on_number(field: str):
    p, ar, v = ss.place, ss.aspect, ss["in_" + field]
    if v is None:
        return
    if field in ("x", "y"):
        p[field] = v
    else:
        w = v if field == "w" else v / ar
        cx, cy = p["x"] + p["w"] / 2, p["y"] + p["w"] * ar / 2
        p.update(w=w, x=cx - w / 2, y=cy - w * ar / 2)
    clamp(p)


@st.cache_resource(max_entries=8, show_spinner=False)
def parse(key: str, data: bytes):
    return backend.load_svg(data)


@st.cache_data(max_entries=64, show_spinner=False)
def sample(_drawing, key: str, x: float, y: float, w: float, spacing: float, optimize: bool,
           fill: tuple | None) -> list[Stroke]:
    return backend.svg_to_strokes(_drawing, Placement(x, y, w, w * _drawing.aspect), spacing_mm=spacing,
                                  optimize=optimize, fill=backend.FillSettings(*fill) if fill else None)


def on_svg_upload():
    up = ss.get("svg_upload")
    ss.svg_file = (up.name, up.getvalue()) if up is not None else None


# Draw tab: SVG settings on the left (the old sidebar), board preview on the right, robot below.
with TAB_DRAW:
    side, main = st.columns([1, 3], gap="large")
    with side:
        st.subheader("1 · Drawing")
        st.file_uploader("Choose an SVG", type=["svg"], key="svg_upload", on_change=on_svg_upload)
        upload = ss.get("svg_file")
        if upload and ss.get("svg_upload") is None:
            c1, c2 = st.columns([3, 1], vertical_alignment="center")
            c1.caption(f"Using {upload[0]}")
            c2.button("Remove", on_click=lambda: ss.update(svg_file=None), width="stretch")
        sample_label = st.selectbox("or load a sample", list(SAMPLES), key="sample", disabled=bool(upload))

    if upload:
        name, data = upload
        pref = None
    else:
        fname, pref = SAMPLES[sample_label]
        data, name = (SAMPLE_DIR / fname).read_bytes(), fname

    key = hashlib.sha1(data).hexdigest()
    try:
        drawing = parse(key, data)
    except backend.SvgError as e:
        st.error(f"{name}: {e}")
        st.stop()

    if ss.svg_key != key:
        ss.svg_key, ss.aspect, ss.pref_width = key, drawing.aspect, pref
        ss.place = default_place(pref)
        log(f"Loaded {name}")

    moved = ss.get("board")
    if moved and moved.get("nonce") != ss.last_nonce:
        ss.last_nonce = moved["nonce"]
        ss.place = clamp({"x": moved["x"], "y": moved["y"], "w": moved["width"]})
    ss.place = clamp(ss.place)
    p = ss.place

    fill = (ss.fill_pen, ss.fill_spacing, ss.fill_min_seg, ss.fill_min_spacing, ss.fill_mode) if ss.fill_on else None
    fill_error = None
    try:
        try:
            strokes = sample(drawing, key, p["x"], p["y"], p["w"], ss.spacing, ss.optimize, fill)
        except backend.SvgError as e:
            if fill is None:
                raise
            fill, fill_error = None, str(e)
            strokes = sample(drawing, key, p["x"], p["y"], p["w"], ss.spacing, ss.optimize, None)
    except backend.SvgError as e:
        st.error(f"{name}: {e}")
        st.stop()

    with side:
        st.caption(f"{name} · {drawing.bbox[2]:.1f} × {drawing.bbox[3]:.1f} SVG units")
        st.subheader("2 · Pen in the gripper")
        cols = st.columns(2)
        for i, m in enumerate(MARKER_IDS):
            cols[i % 2].button(f"{DOT[m]} {m.capitalize()}", key=f"pen_{m}", on_click=lambda m=m: ss.update(pen=m),
                               type="primary" if ss.pen == m else "secondary", width="stretch")
        st.caption(f"The whole drawing uses the {ss.pen} pen, whatever colors the SVG has. No pen changes on the FR3 yet.")

        st.subheader("3 · Fill")
        st.toggle("Hatch filled areas", key="fill_on")
        if fill_error:
            st.error(f"Hatching failed, outlines only: {fill_error}")
        if ss.fill_on:
            with st.expander("Fill settings (measure on the real pen)", expanded=True):
                c1, c2 = st.columns(2)
                c1.number_input("Pen width (mm)", 0.1, 10.0, step=0.1, key="fill_pen")
                c2.number_input("Hatch spacing (mm)", 0.1, 50.0, step=0.1, key="fill_spacing")
                c1.number_input("Min segment (mm)", 0.0, 200.0, step=1.0, key="fill_min_seg")
                c2.number_input("Min spacing (mm)", 0.1, 50.0, step=0.1, key="fill_min_spacing")
                st.radio("Fill type", ["linear", "contour"], key="fill_mode", horizontal=True, format_func=str.capitalize)

        with st.expander("Drawing settings"):
            st.number_input("Curve sampling (mm)", 0.5, 20.0, step=0.5, key="spacing")
            st.checkbox("Optimize stroke order (shorter pen-up travel)", key="optimize")
            if not BOARD:
                st.number_input("Board width (mm)", 50.0, 2000.0, step=10.0, key="board_w")
                st.number_input("Board height (mm)", 50.0, 2000.0, step=10.0, key="board_h")

        h = p["w"] * ss.aspect
        m = ss.margin
        st.subheader("Checks")
        shown = [w for w in drawing.warnings if not (fill and w == FILL_OUTLINE_WARNING)]
        for w in shown:
            st.warning(w)
        if p["x"] < m or p["y"] < m or p["x"] + p["w"] > ss.board_w - m or p["y"] + h > ss.board_h - m:
            st.warning(f"The drawing reaches into the {m:.0f} mm edge margin.")
        if not BOARD:
            st.info("Board size set by hand. Touch the board in the Calibration tab before drawing.")
        if not strokes:
            st.warning("Nothing to draw: no visible strokes found.")

    with main:
        c1, c2 = st.columns([1, 1], vertical_alignment="center")
        c1.segmented_control("View", ["Artwork", "Robot path"], key="view", label_visibility="collapsed")
        with c2:
            b1, b2, b3 = st.columns(3)
            b1.button("Center", on_click=lambda: ss.update(place=centered(ss.place["w"])), width="stretch")
            b2.button("Fit to board", on_click=lambda: ss.update(place=centered(fit_width())), width="stretch")
            b3.button("Reset", on_click=lambda: ss.update(place=default_place(ss.get("pref_width"))), width="stretch")

        color = MARKERS[ss.pen]
        art = {"markup": drawing.markup, "bbox": list(drawing.bbox), "key": key}
        hatches = [s for s in strokes if s.source.startswith("fill-")]
        if hatches:
            bx, by, bw, _ = drawing.bbox
            k = bw / p["w"]
            svg_xy = lambda q: f"{bx + (q[0] - p['x']) * k:.3f},{by + (q[1] - p['y']) * k:.3f}"
            lines = "".join(
                f'<path data-sid="{s.source.split(".")[0]}" d="M{" L".join(map(svg_xy, s.points))}" stroke="{s.svg_color}" '
                f'stroke-width="{ss.fill_pen * k:.4g}" stroke-linecap="round" stroke-linejoin="round" fill="none"/>'
                for s in hatches)
            head, _, tail = drawing.markup.rpartition("</svg>")
            art = {**art, "markup": head + lines + "</svg>" + tail, "key": f"{key}|{fill}|{p['w']:.3f}"}

        board_component(
            board={"w": ss.board_w, "h": ss.board_h, "margin": ss.margin},
            place={"x": p["x"], "y": p["y"], "width": p["w"]},
            aspect=ss.aspect, art=art, view="path" if ss.view == "Robot path" else "art",
            strokes=[{"p": [[round(x, 2), round(y, 2)] for x, y in s.points], "c": color} for s in strokes],
            recolor={s.source.split(".")[0]: color for s in strokes},
            key="board", default=None,
        )

        for f, v in (("x", p["x"]), ("y", p["y"]), ("w", p["w"]), ("h", h)):
            ss["in_" + f] = round(v, 1)
        c = st.columns(4)
        c[0].number_input("x, left edge (mm)", step=0.5, key="in_x", format="%.1f", on_change=on_number, args=("x",))
        c[1].number_input("y, top edge (mm)", step=0.5, key="in_y", format="%.1f", on_change=on_number, args=("y",))
        c[2].number_input("Width (mm)", step=0.5, min_value=0.0, key="in_w", format="%.1f", on_change=on_number, args=("w",))
        c[3].number_input("Height (mm)", step=0.5, min_value=0.0, key="in_h", format="%.1f", on_change=on_number, args=("h",))
        st.caption("Board coordinates match SVG: origin at the top-left corner (the first touched point), x to the right, y down.")

        final = [Stroke(points=s.points, svg_color=s.svg_color, marker=ss.pen, source=s.source) for s in strokes]
        ss.stroke_list = StrokeList(ss.board_w, ss.board_h, Placement(p["x"], p["y"], p["w"], h), final)
        ink = sum(s.length() for s in strokes)
        travel = sum(math.dist(a.points[-1], b.points[0]) for a, b in zip(strokes, strokes[1:]))
        cols = st.columns(5)
        cols[0].metric("Strokes", len(strokes))
        cols[1].metric("Points", sum(len(s.points) for s in strokes))
        cols[2].metric("Ink", f"{ink / 1000:.2f} m" if ink >= 1000 else f"{ink:.0f} mm")
        cols[3].metric("Pen-up travel", f"{travel / 1000:.2f} m" if travel >= 1000 else f"{travel:.0f} mm")
        cols[4].metric("Robot time", f"{int(robot_time(ss.stroke_list) // 60)}:{int(robot_time(ss.stroke_list) % 60):02d} min"
                       if strokes else "0:00 min")
    st.divider()
    draw_robot_section(ss.stroke_list)
    with st.expander("Log"):
        st.code("\n".join(ss.log[:200]) or "Nothing yet.", language=None)
