"""End-to-end check in the MuJoCo simulation, wired like the app: draw two strokes, erase only the first, then the
camera loop (auto) must find the second one, raise the force by 2 N, erase it and report the board clean.
Every Go home goes through the dry run first. Needs the FR3 model (assets/fetch-fr3-model.sh). About 1-2 minutes.

    .venv/bin/python tests/run_sim_erase_loop.py
"""
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]            # the repository root
sys.path.insert(0, str(ROOT))
from drawing import board, camera as cam                      # noqa: E402
from drawing.erase_loop import EraseLoop                        # noqa: E402
from motion import dryrun, franka, simrobot, trajectory  # noqa: E402

t_start = time.time()
say = lambda *a: print(f"[{time.time() - t_start:6.1f}s]", *a, flush=True)  # noqa: E731
PEN, EE = 100.0, franka.eraser_pose(60, 40, 80, 0)
corners = simrobot.board_corners()
T_mm = board.frame_from_3_points(*[[v * 1000 for v in corners[k]] for k in board.POINTS])
T, (W, H, _) = board.to_robot(T_mm), board.board_size(*[[v * 1000 for v in corners[k]] for k in board.POINTS])
MOTION = {"v_contact": 0.1, "v_free": 0.25, "hover_m": 0.02, "near_m": 0.01}

FR = franka.FrankaClient()
FR.connect("sim", realtime=False)


def wait(pred, what, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = FR.poll()
        if pred(s):
            return s
        time.sleep(0.1)
    raise TimeoutError(what)


def finished_after(t0):
    return lambda s: (s.get("finished") or {}).get("t", 0) > t0 or s.get("mode") == "error"


def photo():
    t0 = time.time()
    FR.send("ink")
    wait(lambda s: s.get("ink_t", 0) >= t0, "ink")
    return cam.sim_photo(camera.cfg, cam.ink_to_board_mm(FR.status.pop("ink", []), T_mm))


def mm_lines(lines):                                   # DrawBot mm (y down) -> motion board m (y up)
    return [np.column_stack([l[:, 0], -l[:, 1]]) / 1000.0 for l in lines]


def erase_job(boxes, force, margin=10.0, lane=40.0):
    pl = []
    for x0, y0, x1, y1 in boxes:
        pts = trajectory.zigzag(x0 - margin, y0 - margin, x1 + margin, y1 + margin, lane, 0.3, there_and_back=True)
        pl += mm_lines([pts])
    return {"T_board": T, "polylines": pl, "force": force, "k_normal": 600.0, "motion": MOTION, "ee": EE.tolist(),
            "mode": "erasing", "approach": True, "force_loop": True}


def current_q():                                       # same as the app's current_q
    while True:
        q = FR.poll().get("q")
        if q is not None and np.all(np.array(q) >= franka.Q_MIN) and np.all(np.array(q) <= franka.Q_MAX):
            return q
        time.sleep(0.05)


def go_home():
    args = {"v": 0.3, "lift_v": 0.05}
    r = dryrun.check("go_home", args, current_q(), T, (W / 1000, H / 1000), PEN, EE)
    say("dry run:", r["message"], f"({r['seconds']:.1f} s)")
    if not r["ok"]:
        return r["message"]
    FR.send("go_home", args)


wait(lambda s: s.get("connected") == "sim" and s.get("q") is not None, "connect")
FR.send("pen", PEN)
with tempfile.TemporaryDirectory() as tmp:
    cam.REFERENCE = {"real": Path(tmp) / "r.png", "sim": Path(tmp) / "rs.png"}
    camera = cam.Camera("sim")
    say("locate:", camera.locate(photo())["message"])
    say("save clean board:", camera.save_reference(photo())[1])

    A = np.array([[100.0, 150.0], [200.0, 150.0]])
    B = np.array([[320.0, 260.0], [400.0, 260.0]])
    t0 = time.time()
    FR.send("draw", {"T_board": T, "polylines": mm_lines([A, B]), "force": 3.0, "k_normal": 600.0, "motion": MOTION,
                     "force_loop": True})
    s = wait(finished_after(t0), "draw")
    say("drawn:", s.get("mode"), s.get("error", ""), "drawn_mm", s.get("done", {}).get("drawn_mm"))
    roi = (60.0, 110.0, 440.0, 300.0)
    r = camera.check(photo(), roi=roi)
    say("camera after drawing:", r["message"], r["boxes"])
    assert len(r["boxes"]) == 2, r["boxes"]

    box_a = [b for b in r["boxes"] if b[0] < 250][0]
    FR.send("draw", erase_job([box_a], 5.0))           # the user's erase covers only stroke A
    checks = []

    def check():
        res = camera.check(photo(), roi=roi)
        checks.append(res)
        say("camera:", res["message"], res["boxes"])
        return res

    loop = EraseLoop(auto=True, step_n=2.0, force=5.0, max_force=20.0, first="erase", home=go_home,
                     erase=lambda boxes, f: FR.send("draw", erase_job(boxes, f)), check=check)
    last = None
    while loop.active:
        loop.tick(FR.poll())
        if loop.stage != last:
            say("stage:", loop.stage)
            last = loop.stage
        time.sleep(0.2)
    say("RESULT:", loop.stage, "|", loop.message)
    for h in loop.history:
        print("   ", h)
    out = Path(__file__).resolve().parents[1] / "logs"
    out.mkdir(exist_ok=True)
    for i, c in enumerate(checks):
        (out / f"sim_erase_loop_check{i + 1}.png").write_bytes(c["debug"])
    say(f"camera pictures: {out}/sim_erase_loop_check*.png")
FR.close()
sys.exit(0 if loop.stage == "clean" and loop.round == 1 else 1)
