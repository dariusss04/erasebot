<p align="center">
  <img src="docs/images/banner.svg" alt="EraseBot" width="100%">
</p>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white" alt="Python 3.10"></a>
  <a href="https://franka.de/"><img src="https://img.shields.io/badge/robot-Franka%20Research%203-1f2328" alt="Franka Research 3"></a>
  <a href="https://mujoco.org/"><img src="https://img.shields.io/badge/sim-MuJoCo-0b7285" alt="MuJoCo"></a>
  <a href="https://streamlit.io/"><img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit"></a>
  <img src="https://img.shields.io/badge/tests-93%20passing-2ea44f" alt="93 tests passing">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center">
  <b>Upload an SVG. The robot draws it with a pen, wipes it away with a pad on the same tool,<br>
  and a wrist camera checks that the board is really clean.</b><br>
  No RoboDK, no ROS. Just Python on top of <code>pylibfranka</code> and a 1 kHz torque controller.
</p>

<p align="center">
  <a href="docs/videos/01-impl-draw-and-erase.mp4">
    <img src="docs/gifs/impl-draw-and-erase.gif" alt="The FR3 draws IMPL on the whiteboard and erases it" width="720">
  </a>
  <br>
  <sub>Draw and erase "IMPL", 16x speed. Click for the full video.</sub>
</p>

---

## Highlights

|  |  |
|---|---|
| ✏️ **Any SVG to pen strokes** | Paths, circles, polygons and filled shapes (hatched). Curves are drawn in one smooth motion; the robot only stops at sharp corners. |
| 🧽 **Erase what you drew** | The pad wipes the area the pen really touched (recorded live) in overlapping zig-zag lanes. Or type any area in. |
| 🤏 **Constant, gentle pressure** | A Cartesian impedance controller keeps the pen soft against the board. A force loop on top holds 2.5 N, whatever the friction. |
| 📷 **Camera check** | A wrist RealSense finds leftover ink and sends the robot back to exactly those spots, step by step or fully automatic. |
| 🎯 **Calibrate from the app** | Touch three board corners in free drive. Teach the pad by laying it flat on a cross the pen drew. |
| 🖥️ **Runs without a robot** | The same robot code runs against a MuJoCo model of the FR3. The whole app and all tests work on a laptop. |

## See it in action

<table>
  <tr>
    <td align="center" width="33%">
      <a href="docs/videos/04-heart-draw.mp4"><img src="docs/gifs/heart-draw.gif" alt="Drawing a heart"></a><br>
      <sub><b>Draw a heart</b> · 2x</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/videos/02-impl-erase-close-up.mp4"><img src="docs/gifs/impl-erase-close-up.gif" alt="Erasing IMPL, close-up"></a><br>
      <sub><b>Erase, close-up</b> · 8x</sub>
    </td>
    <td align="center" width="33%">
      <a href="docs/videos/05-hatched-circle-draw-and-erase-5x-speed.mp4"><img src="docs/gifs/hatched-circle.gif" alt="Drawing and erasing a hatched circle"></a><br>
      <sub><b>Filled circle</b> · 30x</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="docs/videos/03-robot-face-erase.mp4"><img src="docs/gifs/robot-face-erase.gif" alt="Erasing a robot face" width="720"></a><br>
  <sub><b>Erase a robot face</b> · 16x</sub>
</p>

<sub>The GIFs are sped up. Click any of them for the full video. All videos are in <a href="docs/videos/"><code>docs/videos/</code></a>; video 05 is itself recorded at 5x speed (5 min 40 s in real time).</sub>

## The app

Place the drawing on a live model of the board, see the exact path the pen will take, then press Draw.

<p align="center">
  <img src="docs/images/ui-draw.png" alt="Draw tab: the SVG placed on the board" width="100%">
</p>

<table>
  <tr>
    <td width="50%"><img src="docs/images/ui-drawing-live.png" alt="Drawing live in the simulation"><br><sub><b>Drawing live.</b> Progress and the robot's view while it draws.</sub></td>
    <td width="50%"><img src="docs/images/ui-erase.png" alt="Erase tab"><br><sub><b>Erase.</b> Pressure, speed, area and the camera check.</sub></td>
  </tr>
</table>

## How it works

<p align="center">
  <img src="docs/images/pipeline.svg" alt="SVG to strokes to a 1 kHz path to impedance and force control to the FR3; the erase area feeds a zig-zag wipe, and the camera sends leftover spots back" width="100%">
</p>

<details>
<summary><b>Two processes</b>: the control loop never waits for the browser</summary>
<br>

The Streamlit app and the robot run in separate processes. The robot process owns the FR3 (the Franka Control
Interface allows one client) and runs the control loop at 1 kHz. It gets real-time priority, its own CPU core and
locked memory, so the browser or the app can never delay a control tick. The app sends commands (draw, erase, jog,
free drive, go home) and reads the live pose, force and progress from shared memory.
</details>

<details>
<summary><b>Board frame</b>: three touches, shared with the camera</summary>
<br>

Three points touched with the pen tip (top-left, top-right, bottom-right) define the board frame: x along the top
edge, y down, z out of the board. With the camera, the three points are corners of ArUco markers, so the robot and
the camera share the same frame. A small correction (raise the board, or tilt it left to right or top to bottom)
fixes areas where the pen draws too light or too hard.
</details>

<details>
<summary><b>Controller</b>: impedance with a force loop on top</summary>
<br>

A Cartesian impedance law, `tau = J^T (K e + D (v_target - v)) + coriolis + null-space posture spring`, with the
stiffness set in the board frame: soft into the board (600 N/m), stiffer along it (1000 N/m). Damping acts on the
velocity error, not on the velocity, so it does not brake the motion.

A spring alone does not give a constant force: joint friction and calibration errors change the pressure from place
to place. So a slow force loop runs on top. Before each stroke it tares the force estimate in the air, presses
until the force is there, then moves the spring target deeper or back until the estimate matches the requested
force (at most 20 N).
</details>

<details>
<summary><b>Erasing</b>: a pad taught once, wiped in lanes</summary>
<br>

The pad's pose on the tool is four numbers (tilt, along, out, around), taught once. The robot moves to a recorded
erase pose (up, across at a safe height, straight down), turns the pad flat, and wipes the area in lanes as wide as
the pad, each lane there and back. Pressure presets are Light / Normal / Firm (4 / 6 / 10 N), speed presets
Slow / Normal / Fast (30 / 60 / 100 mm/s).
</details>

<details>
<summary><b>Safety</b>: rate limits, joint springs and a dry run</summary>
<br>

- Every torque command is rate limited against the torque the robot really applied, so it never jumps.
- Soft springs keep every joint away from its limits.
- Moves near the board are straight Cartesian moves; Go home always lifts the tool away from the board first.
- Optional dry run: Go home and Go to erase pose are simulated in MuJoCo first, with the board as an obstacle.
  If any part would touch the board or the table, the robot does not move.
- After an error, the app shows a short report (joint limits, control loop timing, torque steps, network) that
  says which one caused it.
</details>

## Quick start (simulation, any OS)

```bash
git clone https://github.com/dariusss04/erasebot.git
```

```bash
cd erasebot && python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
assets/fetch-fr3-model.sh
```

```bash
.venv/bin/streamlit run app/streamlit_app.py --server.address localhost
```

Then, in the app:

1. **Robot** tab: keep "Simulation" on, Connect.
2. **Calibration** tab: "Simulation: record the board's three corners at once", then Save this board.
3. **Draw** tab: pick a sample (for example "IMPL, single strokes"), place it, Draw.
4. **Erase** tab: Erase. The area comes from the drawing.

## On the real robot

<details>
<summary><b>Requirements</b></summary>
<br>

- Ubuntu 22.04 with a real-time (PREEMPT_RT) kernel and Python 3.10.
- A Franka Research 3 with the Franka Hand and FCI enabled. `pylibfranka` must match the robot's system version.
- A pen in the gripper and a wiping pad on the same tool. The pad's position is taught in the app.
- Optional: an Intel RealSense on the wrist and four printed ArUco markers on the board, for the camera check.
</details>

<details>
<summary><b>One-time PC setup</b></summary>
<br>

Before the first run after a PC start, set the CPU to full speed:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
```

Once per PC, allow real-time priority: add your user to a `realtime` group and add
`@realtime - rtprio 99` and `@realtime - memlock unlimited` to `/etc/security/limits.conf`, then log in again.
</details>

<details>
<summary><b>Draw and erase</b></summary>
<br>

1. In Desk, unlock the joints, home the gripper once after power-on (no pen), activate FCI.
2. Optional connection check, without the app:
   ```bash
   .venv/bin/python -m motion.check_fci <robot-ip>
   ```
3. **Robot** tab: Simulation off, enter the robot's IP (`172.16.0.2` is only a placeholder), Connect.
   The line under Connect should say "real-time priority on". Open the gripper, hold the pen, Grasp pen.
4. **Calibration** tab: send the pen length (Franka Hand TCP to pen tip), touch and save the board, teach the pad
   on a drawn cross, record the erase pose.
5. **Draw** tab: Draw. **Erase** tab: Go to erase pose, Erase.

Keep a hand on the user stop. Stop the robot with the user stop or the app's Stop buttons, never by killing the
program while it moves.
</details>

<details>
<summary><b>Camera check</b></summary>
<br>

Once per setup: touch the board at the marker corners, Go home, then in **Calibration → Camera**: Locate the board
(all four markers green) and Save clean board with the board wiped. In the **Erase** tab, turn on the camera
check and choose Ask me or Auto. The marker layout is in `camera/board.yaml`.
</details>

Settings are saved to `~/.erasebot-settings.json` and saved boards to `~/erasebot-boards/`.

## Project structure

```
app/        Streamlit app and its board component
drawing/    SVG pipeline, strokes, board frame, camera link, camera erase loop
motion/     impedance controller, trajectories, 1 kHz loop with force control,
            robot process, MuJoCo simulation, dry run, FCI check
camera/     whiteboard_camera package (markers, top-down view, ink detection)
svg/        sample drawings
tests/      unit and simulation tests
assets/     script that fetches the FR3 model (MuJoCo Menagerie)
docs/       videos, GIFs and images
```

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

93 tests, no robot needed. The robot tests run the real robot code against the simulated FR3, so they need the
FR3 model (see Quick start).

## Credits

Built in a university robotics lab course as a group project. The camera package (`camera/whiteboard_camera`) and
the camera check were developed by teammates. The FR3 model comes from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0).

## License

[MIT](LICENSE)
