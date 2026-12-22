"""Erase, check with the camera, erase what is left: at most MAX_ROUNDS extra rounds.

    erase sent -> finished -> go home -> finished -> wait SETTLE_S -> camera check
       ^                                                                  |
       |               no boxes left ............................. done (clean)
       |               MAX_ROUNDS extra rounds done .............. done (ink left, boxes shown)
       |               auto: force + step  /  manual: ask the user
       +-- erase the boxes <- (erase pose first, if one is used) <-------+

Pure logic: no Streamlit and no robot here. The app hands it four actions and calls tick(robot status) about twice
a second. A step counts as finished when the robot process reports finished after the step was sent.
"""
import time

MAX_ROUNDS = 3            # extra erase rounds after the first erase
SETTLE_S = 1.0            # wait at home before the photo: the arm comes to rest
TIMEOUT_S = 900.0         # a step that never finishes ends the loop
END = ("clean", "ink_left", "stopped", "failed")
TEXT = {"erasing": "Erasing", "to_pose": "Going to the erase pose", "homing": "Going home for the photo",
        "settling": "At home, letting the arm settle", "asking": "Ink left: waiting for you",
        "clean": "Board clean", "ink_left": "Ink left after the last round", "stopped": "Stopped",
        "failed": "Stopped with a problem"}


class EraseLoop:
    def __init__(self, *, auto, step_n, force, max_force, home, erase, check, to_erase_pose=None, first="erase",
                 rounds=MAX_ROUNDS, now=None):
        """auto: raise the force by step_n and erase again by itself; else ask first.
        force: the force of the erase that was just sent (first="erase"), or of the next erase (first="check").
        home(): send Go home. erase(boxes, force): send an erase of these boxes (board mm). check(): the camera's
        answer (drawing.camera.Camera.check). to_erase_pose(): send the move to the erase pose, or None if the
        erase starts from wherever the arm is.
        first: "erase" = the user's erase was just sent; "check" = start by going home and looking."""
        self.auto, self.step, self.force, self.max_force = auto, float(step_n), float(force), float(max_force)
        self.home, self.erase, self.check, self.to_erase_pose = home, erase, check, to_erase_pose
        self.rounds, self.round = rounds, 0
        self.result, self.boxes, self.suggested, self.message = None, None, None, ""
        self.history = []
        now = time.time() if now is None else now
        if first == "erase":
            self.stage, self.sent_at = "erasing", now
            self.history.append(f"Erase the area with {self.force:.1f} N")
        else:
            self._send("homing", self.home, now)

    @property
    def active(self):
        return self.stage not in END

    def _send(self, stage, action, now):
        """Run the action. An action that returns a text refused to move (e.g. the dry run found a collision):
        the loop ends with that text."""
        self.stage, self.sent_at = stage, now
        refused = action()
        if isinstance(refused, str):
            self._end("failed", refused)

    def _end(self, stage, message):
        self.stage, self.message = stage, message
        self.history.append(message)

    def _finished(self, status):
        f = status.get("finished")
        return f is not None and f.get("t", 0.0) >= self.sent_at

    def tick(self, status, now=None):
        """Advance by the robot's status (FrankaClient.poll()). Call it often; it never blocks except for the photo."""
        now = time.time() if now is None else now
        if not self.active or self.stage == "asking":
            return
        if status.get("mode") in ("error", "offline"):
            self._end("failed", f"The robot stopped: {status.get('error') or status.get('mode')}. Recover, then "
                                "start again.")
            return
        if self.stage in ("erasing", "homing", "to_pose"):
            if not self._finished(status):
                if now - self.sent_at > TIMEOUT_S:
                    self._end("failed", f"No answer from the robot for {TIMEOUT_S:.0f} s.")
                return
            if self.stage == "erasing":
                if (status.get("done") or {}).get("stopped"):
                    self._end("stopped", "Erasing was stopped with the Stop button: the camera check ends here.")
                    return
                self._send("homing", self.home, now)
            elif self.stage == "homing":
                self.stage, self.settle_until = "settling", now + SETTLE_S
            else:                                                    # at the erase pose: erase the boxes
                self._send("erasing", lambda: self.erase(self.boxes, self.force), now)
            return
        if self.stage == "settling" and now >= self.settle_until:
            self._look(now)

    def _look(self, now):
        self.result = r = self.check()
        if not r["ok"]:
            self._end("failed", f"Camera: {r['message']}")
        elif not r["boxes"]:
            self._end("clean", f"Camera: {r['message']}. Done" + (f" after {self.round} extra round(s)."
                                                                  if self.round else "."))
        elif self.round >= self.rounds:
            self._end("ink_left", f"Camera: {r['message']} after {self.rounds} extra rounds. Not erasing again: "
                                  "check the eraser, or erase once more by hand.")
        elif self.auto:
            new = min(self.force + self.step, self.max_force)
            self.history.append(f"Camera: {r['message']}. Force {self.force:.1f} -> {new:.1f} N")
            self.force = new
            self._erase_boxes(now)
        else:
            self.stage, self.suggested = "asking", min(self.force + self.step, self.max_force)
            self.history.append(f"Camera: {r['message']}")

    def approve(self, force, now=None):
        """Manual mode: erase the boxes the camera found, with this force."""
        if self.stage == "asking":
            self.force = min(float(force), self.max_force)
            self._erase_boxes(time.time() if now is None else now)

    def decline(self):
        if self.stage == "asking":
            self._end("stopped", "Left as it is.")

    def cancel(self):
        if self.active:
            self._end("stopped", "Camera check stopped.")

    def _erase_boxes(self, now):
        self.round += 1
        self.boxes = self.result["boxes"]
        self.history.append(f"Extra round {self.round} of {self.rounds}: erase {len(self.boxes)} box(es) with "
                            f"{self.force:.1f} N")
        if self.to_erase_pose is not None:
            self._send("to_pose", self.to_erase_pose, now)
        else:
            self._send("erasing", lambda: self.erase(self.boxes, self.force), now)
