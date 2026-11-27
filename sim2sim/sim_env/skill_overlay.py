"""On-screen display of the keyboard skill sequencer (rl_policy/utils/skill_sequencer.py) in the MuJoCo viewer.

The agent_0 policy process publishes the sequencer state as JSON on PORTS["skill_status"]; this draws
  A. corner text: NOW (unit, key, progress) / NEXT (queued unit, starts in) / BOX state (top left), the last key and
     whether it was accepted / replaced the queued one / ignored (top right), the key map (bottom left)
  B. 3D arrows above the team (midpoint of robot_0 / robot_1 pelvis): green = unit being executed, translucent
     yellow = queued unit, red flash = ignored key; straight arrow for steps (team frame of the robots in the sim, so it
     shows the real walking direction), arc for turns, vertical arrow for lift / put down
Nothing is drawn until the first status message arrives, so scenes without a skill library are unaffected.
Runs in its own thread (10 Hz), never in the physics loop: viewer.set_texts() waits for the render thread and must
not be called while holding viewer.lock() (deadlock), so texts are set outside the lock and only when they change.
"""
import json
import threading
import time

import mujoco
import numpy as np
import zmq

from utils.common import PORTS

GREEN, YELLOW, RED = (0.1, 0.9, 0.25, 0.95), (1.0, 0.85, 0.1, 0.45), (1.0, 0.15, 0.1, 0.9)
HEIGHT = 1.55          # arrow height above the floor (above the robots' heads)
HELP = ("R  lift          F  put down\nW / S  forward / backward\nA / D  left / right\nQ / E  turn cw / ccw\n"
        "(W/A/S/D = robot_0's view)")


class SkillOverlay:
    def __init__(self, model, data, prefixes=("robot_0_", "robot_1_")):
        self.d = data
        self.pelvis = [model.body(f"{p}pelvis").id for p in prefixes[:2]]
        self.sub = zmq.Context.instance().socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, b""); self.sub.setsockopt(zmq.CONFLATE, 1)
        self.sub.connect(f"tcp://127.0.0.1:{PORTS['skill_status']}")
        self.msg, self.t_msg = None, 0.0

    def _poll(self):
        try:
            while True:
                self.msg = json.loads(self.sub.recv_string(flags=zmq.DONTWAIT)); self.t_msg = time.time()
        except zmq.Again:
            pass

    # ------------------------------------------------------------------ text
    @staticmethod
    def _line(e, now):
        if e is None: return "-", "-"
        if now:
            n = 12; k = int(round(n * min(1.0, e["elapsed"] / max(e["dur"], 1e-6)))); e = dict(e, elapsed=round(e["elapsed"], 1))
            return f"{e['key'].upper()}  {e['label']}", f"[{'#' * k}{'.' * (n - k)}] {e['elapsed']:.1f}/{e['dur']:.1f} s"
        return f"{e['key'].upper()}  {e['label']}", f"starts in {max(0.0, e['start_in']):.1f} s"

    def _texts(self, m):
        F = mujoco.mjtFont; G = mujoco.mjtGridPos
        if time.time() - self.t_msg > 1.0:
            return [(F.mjFONT_BIG, G.mjGRID_TOPLEFT, "SKILLS", "waiting for the policy ...")]
        now1, now2 = self._line(m["now"], True); nx1, nx2 = self._line(m["next"], False)
        box = "HELD" if m["hub_now"] == "S1" else "ON THE FLOOR"
        if m["now"] and m["now"]["unit"] in ("lift", "putdown"): box = "LIFTING" if m["now"]["unit"] == "lift" else "PUTTING DOWN"
        out = [(F.mjFONT_BIG, G.mjGRID_TOPLEFT, "NOW\n\nNEXT\n\nBOX", f"{now1}\n{now2}\n{nx1}\n{nx2}\n{box}"),
               (F.mjFONT_NORMAL, G.mjGRID_BOTTOMLEFT, HELP, "")]
        ev = m.get("event")
        if ev and ev["age"] < 2.5:
            tag = {"accepted": "KEY", "replaced": "KEY (replaced queued)", "ignored": "IGNORED"}[ev["kind"]]
            out.append((F.mjFONT_BIG, G.mjGRID_TOPRIGHT, tag, ev["text"] if ev["kind"] == "ignored" else
                        f"{ev['key'].upper()}  {ev['text'].split(' ', 1)[1].replace(' (replaced the queued one)', '')}"))
        return out

    # ------------------------------------------------------------------ 3D
    @staticmethod
    def _add(scn, gtype, rgba, width, a, b):
        if scn.ngeom >= scn.maxgeom: return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32))
        mujoco.mjv_connector(g, gtype, width, np.asarray(a, np.float64), np.asarray(b, np.float64))
        scn.ngeom += 1

    def _arrow(self, scn, e, rgba, c, ex, ey, scale=1.0):
        A = mujoco.mjtGeom.mjGEOM_ARROW; w = 0.05 * scale
        if e["vert"]:
            s = np.sign(e["vert"]); self._add(scn, A, rgba, w, c - s * 0.25 * scale * np.r_[0, 0, 1], c + s * 0.25 * scale * np.r_[0, 0, 1])
        elif abs(e["turn"]) > 1e-3:
            s = np.sign(e["turn"]); r = 0.45 * scale
            for a0 in (np.pi / 2, -np.pi / 2):          # two arcs on opposite sides: reads as a turn from any camera
                pts = [c + r * (np.cos(a) * ex + np.sin(a) * ey) for a in a0 + s * np.linspace(-0.6, 0.6, 9)]
                for a, b in zip(pts[:-2], pts[1:-1]): self._add(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, rgba, 0.6 * w, a, b)
                tan = pts[-1] - pts[-2]; tan /= max(np.linalg.norm(tan), 1e-6)
                self._add(scn, A, rgba, w, pts[-2], pts[-2] + 0.22 * scale * tan)
        else:
            v = e["move"][0] * ex + e["move"][1] * ey; v = v / max(np.linalg.norm(v), 1e-6) * 0.35 * scale
            self._add(scn, A, rgba, w, c - v, c + v)

    def _geoms(self, scn, m):
        scn.ngeom = 0
        if time.time() - self.t_msg > 1.0: return
        p0, p1 = (self.d.xpos[i].copy() for i in self.pelvis)
        ex = np.r_[(p0 - p1)[:2], 0.0]; ex /= max(np.linalg.norm(ex), 1e-6); ey = np.r_[-ex[1], ex[0], 0.0]
        c = np.r_[0.5 * (p0 + p1)[:2], HEIGHT]
        if m["now"]: self._arrow(scn, m["now"], GREEN, c, ex, ey)
        if m["next"]: self._arrow(scn, m["next"], YELLOW, c + np.r_[0, 0, 0.0 if not m["now"] else 0.45], ex, ey, 0.7 if m["now"] else 1.0)
        ev = m.get("event")
        if ev and ev["kind"] == "ignored" and ev["age"] < 1.5 and int(ev["age"] * 6) % 2 == 0:
            self._arrow(scn, ev, RED, c - np.r_[0, 0, 0.35], ex, ey, 0.8)

    def update(self, viewer):
        self._poll()
        texts = self._texts(self.msg) if self.msg is not None else []
        if not texts: return
        key = [(int(f), int(g), a, b) for f, g, a, b in texts]
        if key != self._last_texts:
            viewer.set_texts(texts); self._last_texts = key      # outside viewer.lock(): set_texts waits for the renderer
        if self.msg is not None:
            with viewer.lock():
                self._geoms(viewer.user_scn, self.msg)

    def start(self, viewer, hz=10.0):
        self._last_texts = None

        def loop():
            warned = False
            while viewer.is_running():
                try:
                    self.update(viewer)
                except Exception as e:
                    if not warned: print(f"[skill_overlay] {type(e).__name__}: {e}"); warned = True
                time.sleep(1.0 / hz)
        threading.Thread(target=loop, daemon=True).start()
