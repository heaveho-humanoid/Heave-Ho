"""Offline check of the keyboard skill sequencer (rl_policy/utils/skill_sequencer.py) with an interactive bundle.

  1. two independent sequencers (= the two agent processes) get the same key script, the second one a tick later:
     their references must be identical (start grid)
  2. the key script: invalid keys are ignored, a second key replaces the queued one, holds between units;
     the reference stays continuous (joint / pelvis jumps), contact is 1 exactly while the box is held
  3. every obs term of the bundle is built (both agents in one process) and the ONNX runs while keys are pressed
  python scripts/test_skill_sequencer.py   (default bundle: checkpoints/box_carry_policy)
"""
import argparse, os, sys, types
import numpy as np
import yaml
sys.path.append("."); sys.path.append("rl_policy")
from rl_policy.observations import Observation, ObsGroup
from rl_policy.utils import skill_sequencer as ss
from rl_policy.utils.onnx_module import ONNXModule
from utils.strings import resolve_matching_names_values

ap = argparse.ArgumentParser(); ap.add_argument("--bundle", default="checkpoints/box_carry_policy"); a = ap.parse_args()
ss.TRIM_EVERY = 10 ** 9     # this test reads the whole buffer by absolute frame index: keep every frame
cfg0 = yaml.safe_load(open(os.path.join(a.bundle, "agent_0", "policy_config.yaml")))
lib = os.path.dirname(cfg0["motion_path"].rstrip("/"))
# t -> key; 'x' = invalid at that point (w before the lift), second 'a' replaces the queued 'd'
SCRIPT = {10: "w", 20: "r", 30: "d", 31: "a", 400: "w", 420: "q", 900: "e", 1300: "s", 1700: "f", 1710: "w"}
T = 2600
ok = True


def run_seq(offset):
    seq = ss.SkillSequencer(lib)
    for t in range(T):
        k = SCRIPT.get(t - offset)
        if k: seq.request(k)
        seq.tick(t); seq._extend_hold(t + 45)
    seq._extend_hold(T + 45)
    return seq


print("== 1. two processes, keys one tick apart")
A, B = run_seq(0), run_seq(1)
same = all(np.array_equal(A.buf[k][f][:T], B.buf[k][f][:T]) for k in (0, 1) for f in A.buf[k])
ok &= same; print("  references identical:", same)

print("== 2. continuity / contact")
for k in (0, 1):
    b = A.buf[k]; jp = b["joint_pos"][:T]; pel = b["body_pos_w"][:T, A.pelvis]
    dj = np.abs(np.diff(jp, axis=0)).max(); dp = np.linalg.norm(np.diff(pel, axis=0), axis=-1).max()
    good = dj < 0.15 and dp < 0.02; ok &= good
    print(f"  agent_{k}: max joint step {dj:.3f} rad, max pelvis step {dp * 100:.2f} cm/frame {'OK' if good else 'JUMP'}")
c = A.buf[0]["contact"][:T, 0]; edges = np.flatnonzero(np.diff(c) != 0)
print(f"  contact (agent_0 left) changes at frames {edges.tolist()}")
p0, p1 = A.buf[0]["body_pos_w"][T - 1, A.pelvis], A.buf[1]["body_pos_w"][T - 1, A.pelvis]
print(f"  final team: mid {((p0 + p1) / 2)[:2].round(3)}, spacing {np.linalg.norm((p0 - p1)[:2]):.3f} m, "
      f"yaw {np.degrees(np.arctan2(*(p0 - p1)[1::-1])):.1f} deg (expected 0: one cw + one ccw)")

print("== 3. bundle obs + ONNX with keys")
ss._SEQUENCERS.clear()
agents = []
for ag in ("agent_0", "agent_1"):
    cfg = yaml.safe_load(open(os.path.join(a.bundle, ag, "policy_config.yaml")))
    onnx = ONNXModule(os.path.join(a.bundle, ag, "policy.onnx")); shapes = dict(zip(onnx.in_keys, onnx.meta["in_shapes"][0]))
    jn = cfg["isaac_joint_names"]
    sp = types.SimpleNamespace(joint_names=jn, joint_pos=np.zeros(len(jn)), joint_vel=np.zeros(len(jn)),
                               root_ang_vel_b=np.zeros(3), root_quat_b=np.array([1., 0, 0, 0]))
    ji, _, dv = resolve_matching_names_values(cfg["default_joint_pos"], jn, preserve_order=True, strict=False)
    default = np.zeros(len(jn)); default[ji] = dv
    pj = cfg["policy_joint_names"]; ctrl = [jn.index(n) for n in pj]
    ai, _, av = resolve_matching_names_values(cfg["action_scale"], pj, preserve_order=True)
    scale = np.ones(len(pj)); scale[ai] = av
    env = types.SimpleNamespace(state_processor=sp, policy_config=cfg, policy_joint_names=pj, num_actions=len(pj),
                                default_dof_angles=default, controlled_joint_indices=ctrl, action_scale=scale)
    groups, terms = {}, []
    for g, items in cfg["observation"].items():
        funcs = {}
        for n, c in (items or {}).items():
            if c is None: continue
            assert n in Observation.registry, f"{ag}: obs term {n} not registered"
            funcs[n] = Observation.registry[n](env=env, **c); terms.append(funcs[n])
        groups[g] = ObsGroup(g, funcs)
    for t in terms: t.reset()
    agents.append(dict(name=ag, onnx=onnx, shapes=shapes, groups=groups, terms=terms, default=default, ctrl=ctrl, scale=scale,
                       state={"q_target": default.copy(), "action": np.zeros(len(pj)), "paused": False}))
print("  sequencers in this process:", len(ss._SEQUENCERS))
seen_contact = set()
for step in range(T):
    k = SCRIPT.get(step)
    if k: ss.handle_key(k)
    for A_ in agents:
        for t in A_["terms"]: t.update(A_["state"])
        obs = {g: grp.compute()[None].astype(np.float32) for g, grp in A_["groups"].items()}
        if step == 0:
            for g, v in obs.items():
                if g in A_["shapes"]:
                    good = list(v.shape) == list(A_["shapes"][g]); ok &= good
                    print(f"  {A_['name']} {g:20s} {v.shape} onnx {A_['shapes'][g]} {'OK' if good else 'MISMATCH'}")
        ts = {int(t.t[0]) for t in A_["terms"] if hasattr(t, "t")}; assert len(ts) == 1, ts
        seen_contact.add(float(A_["groups"]["command"].funcs["ref_object_contact_future"].compute()[0]))
        act = A_["onnx"]({k_: obs[k_] for k_ in A_["onnx"].in_keys if k_ in obs})["action"].reshape(-1)
        assert act.shape[0] == 23 and np.isfinite(act).all()
        A_["state"]["action"] = act; A_["state"]["q_target"] = A_["default"].copy(); A_["state"]["q_target"][A_["ctrl"]] += act * A_["scale"]
print(f"  {T} steps, ONNX ran for both agents; contact values seen {sorted(seen_contact)}")
print("ALL OK" if ok else "SOME CHECKS FAILED")
