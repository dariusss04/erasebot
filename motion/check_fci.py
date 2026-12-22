"""Find out why torque control stops, without the UI. Nobody touches the arm while it runs (about 10 s).

    timeout -s KILL 30 .venv/bin/python -m motion.check_fci <robot-ip>

pylibfranka keeps Python's lock while it waits for the robot, so Ctrl+C cannot stop a hang: timeout does.
Add --plain to leave out the speed-ups (no garbage-collector pause protection, normal thread switching).

Stage 1 sends zero torque (the robot's own gravity compensation only, none of our controller).
Stage 2 sends our free-drive torque. If stage 1 fails, the cause is the setup (network timing, real-time,
Desk settings); if only stage 2 fails, it is our controller. Robot IP "sim" runs it against the simulation. Each robot call prints a line first,
so a hang shows which call it is (libfranka waits for the robot without a timeout).
"""
import gc
import subprocess
import sys
import time

import numpy as np

from . import controller, franka

SECONDS = 5.0


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def stage(name, robot, model, Torques, torque):
    """Run one torque law for SECONDS. Returns a line of numbers, or the error."""
    arm = franka.FrankaArm(robot, model, Torques)
    say(f"{name}: starting torque control ...")
    arm.start()
    say(f"{name}: started, running {SECONDS:.0f} s")
    tau, ticks, lost, dq_max, step_max, work_max, work_sum = np.zeros(7), 0, 0, 0.0, 0.0, 0.0, 0.0
    raw_last, raw_max = None, 0.0
    t0 = time.perf_counter()
    try:
        while True:
            s = arm.state()
            lost += s["ticks"] - 1
            raw = s["coriolis"] + torque(s)
            if raw_last is not None and ticks > 10:
                raw_max = max(raw_max, np.abs(raw - raw_last).max())
            raw_last = raw
            new = controller.rate_limit(raw, tau)
            step_max, tau = max(step_max, np.abs(new - tau).max()), new
            dq_max = max(dq_max, np.abs(s["dq"]).max())
            last = time.perf_counter() - t0 >= SECONDS
            if ticks % 1000 == 0:
                say(f"{name}: tick {ticks}, {lost} lost")
            if last:
                say(f"{name}: ending the session ...")
            work = time.perf_counter() - arm.read_at                  # message in to answer out
            work_sum += work
            work_max = max(work_max, work) if ticks > 10 else 0.0
            arm.step(tau, last)
            ticks += 1
            if last:
                break
    except Exception as e:
        return f"{name}: FAILED after {ticks} ticks ({lost} lost): {e}"
    return (f"{name}: ok, {ticks} ticks, {lost} lost ({100 * lost / max(ticks, 1):.1f} %), "
            f"fastest joint {dq_max:.3f} rad/s, biggest torque step {step_max:.2f} Nm sent "
            f"({raw_max:.2f} Nm before the filter), "
            f"our work per tick {work_sum / max(ticks, 1) * 1000:.2f} ms average, {work_max * 1000:.2f} ms worst "
            f"(must stay well under 1 ms)")


def hold_with_drawing_springs():
    """Torque law: the drawing controller holding the first pose it sees, with the drawing stiffness."""
    hold = {}

    def torque(s):
        if not hold:
            K = controller.stiffness(np.eye(3))
            hold.update(pos=s["pos"].copy(), R=s["R"].copy(), q=s["q"].copy(), K=K, D=controller.damping(K))
        return controller.torque(s["q"], s["dq"], s["J"], s["pos"], s["R"], np.zeros(7), hold["pos"], hold["R"],
                                 hold["K"], hold["D"], hold["q"], np.zeros(7), rate=False)
    return torque


STAGES = {"1": ("1 zero torque", lambda s: np.zeros(7)),
          "2": ("2 our free drive", lambda s: franka.free_torque(s["q"], s["dq"])),
          "3": ("3 drawing springs, holding still", None)}


def run_stage(ip, key, plain=False):
    """One stage = one program run with its own connection: on our FR3 a second torque session in the same
    program hangs at its first readOnce, even on a fresh connection (2026-11-23)."""
    if ip == "sim":
        from . import simrobot as plf
    else:
        import pylibfranka as plf
    say("connecting ...")
    robot = plf.Robot(ip, plf.RealtimeConfig.kEnforce)
    robot.automatic_error_recovery()
    robot.set_collision_behavior(*franka.FREE_COLLISION)
    model = robot.load_model()
    print("joints (rad):", np.round(np.array(robot.read_once().q), 3), flush=True)
    if not plain:
        sys.setswitchinterval(0.0001)                 # same as the robot process in the UI
        gc.disable()
    name, torque = STAGES[key]
    torque = torque or hold_with_drawing_springs()
    try:
        line = stage(name, robot, model, plf.Torques, torque)
    finally:
        gc.enable()
    say(line)
    if "FAILED" in line:
        say("error recovery ...")
        robot.automatic_error_recovery()
    robot.set_collision_behavior(*franka.COLLISION)


def main(ip, plain=False):
    """Each stage as its own program, one after the other."""
    for key in STAGES:
        cmd = [sys.executable, "-m", "motion.check_fci", ip, "--stage", key] + (["--plain"] if plain else [])
        try:
            subprocess.run(cmd, timeout=25)
        except subprocess.TimeoutExpired:
            say(f"stage {key} HUNG and was killed. Do not run anything else; press the user stop, then restart the robot.")
            return


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    plain = "--plain" in sys.argv
    if "--stage" in sys.argv:
        run_stage(args[0], sys.argv[sys.argv.index("--stage") + 1], plain)
    else:
        main(args[0] if args else "172.16.0.2", plain)
