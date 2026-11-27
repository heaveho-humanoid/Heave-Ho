"""Keyboard-driven skill sequencer for the HDMI box skill library (SONIC + residual skill policies).

Replaces the fixed reference motion of a bundle: the observation terms (motion.py, sonic.py, skillbox.py) read their
reference through the MotionDataset interface, and `MotionDataset.create_from_path` returns an agent view of this
sequencer when the motion_path's parent holds a `skill_library.json` (data/motion/g1/skill_library/box1_155).

Behaviour
  * starts holding the S0 stance (box on the floor) = frame 0 of the library's lift (the evaluation-sequence layout)
  * keys (forwarded by BasePolicy.handle_keyboard_button): r lift, f putdown, w / s / a / d one step forward / back /
    left / right, q / e rotate 15 deg clockwise / counter-clockwise. Moves need the box held (S1), r needs S0, f needs S1;
    invalid keys are ignored (logged)
  * a unit starts no earlier than MIN_HOLD frames (0.9 s, the training hold) after the previous unit and no earlier than
    LOOKAHEAD frames after "now", so frames the policy (SONIC previews 0.9 s) has already seen are never changed
  * queue of one: a key pressed while a unit is scheduled / playing is appended after it; pressing again before the
    queued unit becomes visible replaces it (latest wins)
  * each unit is placed in the team frame at the end of the previous one (pelvis midpoint, agent_0 on +x)
  * one sequencer per process holds both agents' references (the team frame needs both); every agent process receives
    the same keys on the same tick (multi_agent_controller broadcast), so all processes build the same schedule
  * a reset of the motion clock (t jumps back, e.g. `]`) restarts from S0
  * the agent_0 process publishes the sequencer state (JSON, PORTS["skill_status"]) every tick; the MuJoCo sim draws it
    (sim_env/skill_overlay.py: corner text + 3D arrows)
"""
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

LOOKAHEAD = 46          # SONIC reads t .. t+45; schedule at >= t+46 so nothing already seen changes
MIN_HOLD = 45           # >= 0.9 s hold before every unit (training data: 0.9-3 s)
GRID = 25               # unit starts snap to a 0.5 s grid so the agent processes (keys arrive ~1 tick apart) agree
NUM_STEPS = 10 ** 9     # "endless" motion for the observation terms (they wrap at num_steps)
HOLD_CHUNK = 250        # hold frames are appended this many at a time, not one per tick
KEEP_BEHIND = 100       # frames kept before the newest clock value; older ones are dropped (nothing reads them)
TRIM_EVERY = 1000       # drop old frames once this many have accumulated
FIELDS = ("body_pos_w", "body_lin_vel_w", "body_quat_w", "body_ang_vel_w", "joint_pos", "joint_vel")
VEL = ("body_lin_vel_w", "body_ang_vel_w", "joint_vel")
_SEQUENCERS: Dict[str, "SkillSequencer"] = {}
LABELS = {"lift": "LIFT", "putdown": "PUT DOWN", "fwd": "FORWARD", "back": "BACKWARD", "left": "LEFT", "right": "RIGHT",
          "rot_cw": "TURN CW", "rot_ccw": "TURN CCW"}


def _qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def _rotz(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw); out = v.copy()
    out[..., 0] = c * v[..., 0] - s * v[..., 1]; out[..., 1] = s * v[..., 0] + c * v[..., 1]
    return out


class SkillSequencer:
    def __init__(self, root: Path):
        from rl_policy.utils.motion import MotionDataset
        self.root = Path(root); self.info = json.load(open(self.root / "skill_library.json"))
        self.key2unit = {u["key"]: name for name, u in self.info["units"].items()}
        self.units = {}
        for name in self.info["units"]:
            per_agent = []
            for k in (0, 1):
                d = self.root / "units" / name / f"agent_{k}"
                ds = MotionDataset.create_from_path(str(d))
                arr = {f: getattr(ds.data, f).astype(np.float32) for f in FIELDS}
                arr["contact"] = np.load(d / "motion.npz")["object_contact"].astype(np.float32)
                per_agent.append(arr)
            self.units[name] = per_agent
        self.body_names, self.joint_names = ds.body_names, ds.joint_names
        self.pelvis = self.body_names.index("pelvis")
        self.motion_info = {}       # per unit, in the team frame (agent_0 on +x): planar move of the team, turn, vertical
        for name, (u0, u1) in self.units.items():
            a0, a1 = u0["body_pos_w"][:, self.pelvis], u1["body_pos_w"][:, self.pelvis]
            mid = 0.5 * (a0 + a1); d_end = (a0 - a1)[-1]
            self.motion_info[name] = dict(move=(mid[-1, :2] - mid[0, :2]).round(3).tolist(),
                                          turn=round(float(np.degrees(np.arctan2(d_end[1], d_end[0]))), 1),
                                          vert={"lift": 1, "putdown": -1}.get(name, 0))
        self.pub = None; self.t_pub = -1; self.event = None
        self.requests: List[str] = []
        self._reset()
        print(f"[skill_sequencer] {self.root.name}: units {list(self.units)} | keys {self.info['keys']}")

    # ---------------------------------------------------------------- buffer
    def _reset(self):
        lift = self.units["lift"]
        self.buf = [{f: lift[k][f][:1].copy() for f in list(FIELDS) + ["contact"]} for k in (0, 1)]
        for k in (0, 1):
            for f in VEL: self.buf[k][f][:] = 0.0
            self.buf[k]["contact"][:] = 0.0
        self.schedule = []          # [(start, end, unit, hub_after)]
        self.hub = "S0"; self.t_seen = 0; self.last_end = 0; self.requests.clear(); self.event = None
        self.base = 0               # absolute frame index of buf[k][f][0] (frame indices below are absolute)

    def _len(self): return self.base + len(self.buf[0]["joint_pos"])

    def _extend_hold(self, upto):
        """hold the last frame (zero velocities) up to index `upto` inclusive"""
        n = self._len()
        if upto < n: return
        add = upto + 1 - n + HOLD_CHUNK
        for b in self.buf:
            for f in b:
                last = b[f][-1:].copy()
                if f in VEL: last[:] = 0.0
                b[f] = np.concatenate([b[f], np.repeat(last, add, 0)])

    def _truncate(self, n):
        for b in self.buf:
            for f in b: b[f] = b[f][:n - self.base]

    def _trim(self):
        """drop frames older than t_seen - KEEP_BEHIND"""
        drop = self.t_seen - KEEP_BEHIND - self.base
        if drop < TRIM_EVERY: return
        for b in self.buf:
            for f in b: b[f] = b[f][drop:].copy()
        self.base += drop

    def _team_frame(self, i):
        i -= self.base
        p0, p1 = self.buf[0]["body_pos_w"][i, self.pelvis, :2], self.buf[1]["body_pos_w"][i, self.pelvis, :2]
        d = p0 - p1; return 0.5 * (p0 + p1), float(np.arctan2(d[1], d[0]))

    def _append(self, name, start):
        self._extend_hold(start - 1); self._truncate(start)
        mid, yaw = self._team_frame(start - 1); qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], np.float32)
        for k in (0, 1):
            u = self.units[name][k]; b = self.buf[k]
            pos = _rotz(u["body_pos_w"], yaw); pos[..., :2] += mid
            new = dict(body_pos_w=pos, body_quat_w=_qmul(np.broadcast_to(qy, u["body_quat_w"].shape), u["body_quat_w"]),
                       body_lin_vel_w=_rotz(u["body_lin_vel_w"], yaw), body_ang_vel_w=_rotz(u["body_ang_vel_w"], yaw),
                       joint_pos=u["joint_pos"], joint_vel=u["joint_vel"], contact=u["contact"])
            for f in b: b[f] = np.concatenate([b[f], new[f].astype(np.float32)])
        return start + len(self.units[name][0]["joint_pos"])

    # ---------------------------------------------------------------- scheduling
    def request(self, key: str):
        self.requests.append(key)

    def _process(self, t):
        while self.requests:
            key = self.requests.pop(0); name = self.key2unit[key]; meta = self.info["units"][name]
            # the last scheduled unit can still be replaced if no frame of it has been seen yet
            replace = bool(self.schedule) and self.schedule[-1][0] >= t + LOOKAHEAD
            hub_before = (self.schedule[-2][3] if len(self.schedule) > 1 else self.hub) if replace else (self.schedule[-1][3] if self.schedule else self.hub)
            if meta["start_hub"] != hub_before:
                print(f"[skill_sequencer] '{key}' ({name}) ignored: needs {meta['start_hub']}, robots will be in {hub_before}")
                why = "lift the box first (R)" if hub_before == "S0" else "box is held - put it down first (F)"
                self.event = dict(key=key, unit=name, kind="ignored", text=f"{key.upper()} {LABELS[name]} ignored: {why}", t=t, **self.motion_info[name])
                continue
            if replace:
                old = self.schedule.pop(); self._truncate(old[0])
                print(f"[skill_sequencer] queued '{old[2]}' replaced by '{name}'")
            prev_end = self.schedule[-1][1] if self.schedule else self.last_end
            start = -(-max(prev_end + MIN_HOLD, t + LOOKAHEAD) // GRID) * GRID
            end = self._append(name, start)
            self.schedule.append((start, end, name, meta["end_hub"]))
            self.event = dict(key=key, unit=name, kind="replaced" if replace else "accepted", t=t, **self.motion_info[name],
                              text=f"{key.upper()} {LABELS[name]}" + (" (replaced the queued one)" if replace else ""))
            state = "starts" if len(self.schedule) == 1 else "queued, starts"
            print(f"[skill_sequencer] '{key}' -> {name} {state} in {(start - t) / 50:.2f} s ({(end - start) / 50:.1f} s long)")

    def tick(self, t: int):
        """called by every agent view on every read; t = the reading term's motion clock"""
        if t < self.t_seen - 1:
            self._reset(); print("[skill_sequencer] motion clock reset -> S0")
        self.t_seen = max(self.t_seen, t)
        self._trim()
        while self.schedule and self.schedule[0][1] <= t:     # finished units
            s, e, name, hub = self.schedule.pop(0); self.hub = hub; self.last_end = e
        self._process(t)
        if self.pub is not None and t != self.t_pub:
            self.t_pub = t; self._publish(t)

    def _entry(self, s, t):
        start, end, name, _ = s
        return dict(unit=name, key=self.info["units"][name]["key"], label=LABELS[name], start_in=(start - t) / 50,
                    elapsed=max(0, t - start) / 50, dur=(end - start) / 50, **self.motion_info[name])

    def _publish(self, t):
        import json as _json
        sched = list(self.schedule)
        now = sched.pop(0) if sched and sched[0][0] <= t else None
        msg = dict(t=t, hub=self.hub if not self.schedule else self.schedule[-1][3], hub_now=self.hub,
                   now=self._entry(now, t) if now else None, next=self._entry(sched[0], t) if sched else None,
                   event=dict(self.event, age=(t - self.event["t"]) / 50) if self.event else None)
        try: self.pub.send_string(_json.dumps(msg), flags=__import__("zmq").DONTWAIT)
        except Exception: pass

    def enable_publisher(self):
        if self.pub is not None: return
        import zmq
        from utils.common import PORTS
        try:
            self.pub = zmq.Context.instance().socket(zmq.PUB); self.pub.bind(f"tcp://*:{PORTS['skill_status']}")
            print(f"[skill_sequencer] publishing status on port {PORTS['skill_status']} (sim overlay)")
        except Exception as e:
            print(f"[skill_sequencer] status publisher disabled: {e}"); self.pub = None

    def view(self, agent: int) -> "_AgentView":
        return _AgentView(self, agent)


class _AgentView:
    """MotionDataset-compatible reader for one agent (used by the observation terms)."""
    def __init__(self, seq: SkillSequencer, agent: int):
        self.seq, self.agent = seq, agent
        self.body_names, self.joint_names = seq.body_names, seq.joint_names
        self.starts, self.ends = np.array([0]), np.array([NUM_STEPS])

    @property
    def num_motions(self): return 1

    @property
    def num_steps(self): return NUM_STEPS

    def get_slice(self, motion_ids, starts, steps=1):
        from rl_policy.utils.motion import MotionData
        if isinstance(steps, int): steps = np.arange(steps)
        t = int(np.asarray(starts).reshape(-1)[0]); self.seq.tick(t)
        idx = t + np.asarray(steps).reshape(-1); self.seq._extend_hold(int(idx.max()))
        b = self.seq.buf[self.agent]
        return MotionData(**{f: b[f][idx - self.seq.base][None] for f in FIELDS})

    def contact_slice(self, t, steps):
        self.seq.tick(int(t)); idx = int(t) + np.asarray(steps).reshape(-1); self.seq._extend_hold(int(idx.max()))
        return self.seq.buf[self.agent]["contact"][idx - self.seq.base]


def is_library_agent_dir(path) -> bool:
    return (Path(path).parent / "skill_library.json").exists()


def get_view(path) -> _AgentView:
    """path = <library>/agent_k"""
    root = str(Path(path).parent.resolve())
    if root not in _SEQUENCERS: _SEQUENCERS[root] = SkillSequencer(Path(root))
    agent = int(Path(path).name.split("_")[1])
    if agent == 0: _SEQUENCERS[root].enable_publisher()     # one status publisher: the agent_0 process
    return _SEQUENCERS[root].view(agent)


SEQ_KEYS = ("w", "a", "s", "d", "q", "e", "r", "f")


def handle_key(key: str) -> bool:
    """forward a key to the sequencer(s) of this process; True if it was a skill key and a sequencer exists"""
    if key not in SEQ_KEYS or not _SEQUENCERS: return False
    for s in _SEQUENCERS.values(): s.request(key)
    return True
