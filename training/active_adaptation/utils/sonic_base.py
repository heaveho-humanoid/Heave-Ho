"""Frozen NVIDIA SONIC (sonic_release, G1 29-DoF) base policy in plain torch.

Reconstructs the g1 encoder -> FSQ -> g1_dyn decoder from `sonic_release/last.pt`
so it can run batched on GPU inside the HDMI env (the official ONNX export is
batch=1 / CPU). Numerically validated against the ONNX export and against
SONIC's own eval dumps by scripts/tests/test_sonic_base.py.

Layout facts (verified against gear_sonic source + eval dumps):
  * IsaacLab joint order (interleaved by tree depth), see SONIC_JOINT_NAMES.
  * proprio (930) = [ang_vel_b hist(10x3) | (jpos - default) hist(10x29) | jvel hist(10x29)
                     | last raw action hist(10x29) | gravity_b hist(10x3)], history oldest->newest.
  * encoder input (640) = per future frame f in [t, t+5, ..., t+45]:
        cmf row f (58) from cat(jpos_fut.flatten(290), jvel_fut.flatten(290)).view(10, 58)
        ori row f (6)  = first two columns of R(robot_pelvis^-1 * ref_pelvis_f), row-major
    concatenated to (10, 64) and flattened frame-major.
  * FSQ: vector_quantize_pytorch.FSQ(levels=[32]*32), no projection layers, pure function.
  * PD target = default + clip(raw, +-20) * SONIC_ACTION_SCALE  (JointPositionActionCfg scale
    = 0.25 * effort / stiffness from G1_CYLINDER_MODEL_12_DEX_CFG; clip from base_env.yaml).
"""
from __future__ import annotations

import math
import os
import pickle
import types
from typing import Sequence

import torch
import torch.nn as nn

SONIC_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)

# robot.data.default_joint_pos of SONIC's own IsaacLab G1 (from eval dump), IsaacLab order.
SONIC_DEFAULT_JOINT_POS = (
    -0.30229777, -0.30530816, -0.00686729, 0.00280379, -0.00243339, 0.00358370,
     0.00445290, -0.00731790, 0.00708873, 0.66864360, 0.67684877, 0.19552255,
     0.19778918, -0.36399716, -0.36082223, 0.20021070, -0.20745973, -0.00087013,
     0.00299194, 0.00416982, 0.00841732, 0.59758680, 0.60063344, 0.00821975,
     0.00927089, 0.00925250, -0.00554553, -0.00469739, 0.00147523,
)

# 0.25 * effort_limit_sim / stiffness per joint (G1_MODEL_12_ACTION_SCALE), IsaacLab order.
SONIC_ACTION_SCALE = (
    0.3506614663788243, 0.3506614663788243, 0.5475464652142303,
    0.3506614663788243, 0.3506614663788243, 0.43857731392336724,
    0.5475464652142303, 0.5475464652142303, 0.43857731392336724,
    0.3506614663788243, 0.3506614663788243, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.43857731392336724, 0.43857731392336724,
    0.43857731392336724, 0.07450087032950714, 0.07450087032950714,
    0.07450087032950714, 0.07450087032950714,
)
SONIC_ACTION_CLIP = 20.0
SONIC_HISTORY_LEN = 10
SONIC_NUM_FUTURE = 10
SONIC_FUTURE_FRAME_SKIP = 5          # dt_future_ref_frames=0.1s @ 50 fps
SONIC_FUTURE_OFFSETS = tuple(i * SONIC_FUTURE_FRAME_SKIP for i in range(SONIC_NUM_FUTURE))
SONIC_NUM_JOINTS = 29
SONIC_ENC_IN = 640
SONIC_PROPRIO = 930
SONIC_TOKEN = 64

# Encoder(g1) + decoder(g1_dyn) weights extracted verbatim (fp32) from sonic_release/last.pt, shipped in-repo.
# Regenerate with `python -m active_adaptation.utils.sonic_base <path/to/sonic_release/last.pt>`.
DEFAULT_CKPT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "sonic", "sonic_release_g1_dyn.pt"))
_SONIC_KEY_PREFIXES = ("actor_module.encoders.g1.module.", "actor_module.decoders.g1_dyn.module.")


# ----------------------------------------------------------------------------- checkpoint
class _Dummy:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        if isinstance(s, dict):
            self.__dict__.update(s)


class _TolerantUnpickler(pickle.Unpickler):
    """The checkpoint pickles trl/transformers classes we neither have nor need."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return _Dummy


def load_sonic_state_dict(path: str = DEFAULT_CKPT) -> dict[str, torch.Tensor]:
    """Accepts either the extracted in-repo file (plain {name: tensor}) or SONIC's full last.pt."""
    shim = types.SimpleNamespace(
        Unpickler=_TolerantUnpickler,
        load=lambda f, **k: _TolerantUnpickler(f, **k).load(),
        __name__="sonic_tolerant_pickle",
    )
    ckpt = torch.load(path, map_location="cpu", weights_only=False, pickle_module=shim)
    return ckpt["policy_state_dict"] if "policy_state_dict" in ckpt else ckpt


def extract_sonic_weights(src: str, dst: str = DEFAULT_CKPT) -> dict[str, torch.Tensor]:
    """Copy only the g1 encoder / g1_dyn decoder tensors of a full SONIC checkpoint to `dst` (values untouched)."""
    sd = load_sonic_state_dict(src)
    keep = {k: v.detach().cpu().clone().contiguous() for k, v in sd.items() if k.startswith(_SONIC_KEY_PREFIXES)}
    assert len(keep) == 24, f"expected 24 tensors, got {len(keep)}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(keep, dst)
    return keep


def _build_mlp(sd: dict[str, torch.Tensor], prefix: str) -> nn.Sequential:
    idx = sorted({int(k[len(prefix) + 1:].split(".")[0]) for k in sd if k.startswith(prefix + ".")})
    layers: list[nn.Module] = []
    for n, i in enumerate(idx):
        w, b = sd[f"{prefix}.{i}.weight"], sd[f"{prefix}.{i}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if n < len(idx) - 1:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


# ----------------------------------------------------------------------------- FSQ
def fsq_quantize(z: torch.Tensor, levels: int = 32, eps: float = 1e-3) -> torch.Tensor:
    """vector_quantize_pytorch.FSQ.bound() forward path for uniform `levels` (no STE needed)."""
    half_l = (levels - 1) * (1 + eps) / 2
    offset = 0.5 if levels % 2 == 0 else 0.0
    shift = math.atanh(offset / half_l)
    bounded = torch.tanh(z + shift) * half_l - offset
    half_width = levels // 2
    return torch.round(bounded) / half_width


# ----------------------------------------------------------------------------- quat (wxyz)
def quat_inv(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """First two columns of R(q), flattened row-major -> (..., 6): [R00,R01,R10,R11,R20,R21]."""
    w, x, y, z = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z); r01 = 2 * (x * y - w * z)
    r10 = 2 * (x * y + w * z);     r11 = 1 - 2 * (x * x + z * z)
    r20 = 2 * (x * z - w * y);     r21 = 2 * (y * z + w * x)
    return torch.stack([r00, r01, r10, r11, r20, r21], dim=-1)


# ----------------------------------------------------------------------------- model
class SonicBase(nn.Module):
    """Frozen SONIC g1 encoder + FSQ + g1_dyn decoder. All inputs/outputs in IsaacLab joint order."""

    def __init__(self, ckpt_path: str = DEFAULT_CKPT):
        super().__init__()
        sd = load_sonic_state_dict(ckpt_path)
        self.encoder = _build_mlp(sd, "actor_module.encoders.g1.module")
        self.decoder = _build_mlp(sd, "actor_module.decoders.g1_dyn.module")
        assert self.encoder[0].in_features == SONIC_ENC_IN and self.encoder[-1].out_features == SONIC_TOKEN
        assert self.decoder[0].in_features == SONIC_TOKEN + SONIC_PROPRIO and self.decoder[-1].out_features == SONIC_NUM_JOINTS
        self.register_buffer("default_joint_pos", torch.tensor(SONIC_DEFAULT_JOINT_POS, dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(SONIC_ACTION_SCALE, dtype=torch.float32))
        self.eval()
        self.requires_grad_(False)

    # --- inference -----------------------------------------------------------
    @torch.no_grad()
    def encode(self, enc_in: torch.Tensor) -> torch.Tensor:
        return fsq_quantize(self.encoder(enc_in))

    @torch.no_grad()
    def forward(self, enc_in: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """enc_in (N,640), proprio (N,930) -> raw action (N,29)."""
        tokens = self.encode(enc_in)
        return self.decoder(torch.cat([tokens, proprio], dim=-1))

    # --- input assembly (batched, torch) --------------------------------------
    @staticmethod
    def build_encoder_input(
        ref_jpos_fut: torch.Tensor,        # (N,10,29)
        ref_jvel_fut: torch.Tensor,        # (N,10,29)
        ref_pelvis_quat_fut: torch.Tensor, # (N,10,4) wxyz, world
        robot_pelvis_quat: torch.Tensor,   # (N,4)    wxyz, world
    ) -> torch.Tensor:
        n = ref_jpos_fut.shape[0]
        # SONIC: command_multi_future = cat(jpos_multi_future.view(N,-1), jvel_multi_future.view(N,-1))
        #        then .reshape(N, num_future, -1)  -> rows mix frames; replicate literally.
        cmf = torch.cat([ref_jpos_fut.reshape(n, -1), ref_jvel_fut.reshape(n, -1)], dim=-1).view(n, SONIC_NUM_FUTURE, 58)
        q_diff = quat_mul(quat_inv(robot_pelvis_quat)[:, None, :].expand(-1, SONIC_NUM_FUTURE, -1), ref_pelvis_quat_fut)
        ori6 = quat_to_rot6d(q_diff)                       # (N,10,6)
        return torch.cat([cmf, ori6], dim=-1).reshape(n, SONIC_ENC_IN)

    def build_proprio(
        self,
        ang_vel_b_h: torch.Tensor,   # (N,10,3)   oldest -> newest
        jpos_h: torch.Tensor,        # (N,10,29)  absolute joint pos
        jvel_h: torch.Tensor,        # (N,10,29)
        action_h: torch.Tensor,      # (N,10,29)  raw SONIC-unit actions
        grav_b_h: torch.Tensor,      # (N,10,3)
    ) -> torch.Tensor:
        n = jpos_h.shape[0]
        return torch.cat([
            ang_vel_b_h.reshape(n, -1),
            (jpos_h - self.default_joint_pos).reshape(n, -1),
            jvel_h.reshape(n, -1),
            action_h.reshape(n, -1),
            grav_b_h.reshape(n, -1),
        ], dim=-1)

    # --- action units ----------------------------------------------------------
    def raw_to_pd_target(self, raw: torch.Tensor) -> torch.Tensor:
        return self.default_joint_pos + raw.clamp(-SONIC_ACTION_CLIP, SONIC_ACTION_CLIP) * self.action_scale

    def pd_target_to_raw(self, target: torch.Tensor) -> torch.Tensor:
        return (target - self.default_joint_pos) / self.action_scale


def joint_permutation(from_names: Sequence[str], to_names: Sequence[str] = SONIC_JOINT_NAMES) -> torch.Tensor:
    """Index tensor p such that x[..., p] reorders `from_names`-ordered data into `to_names` order."""
    return torch.tensor([list(from_names).index(n) for n in to_names], dtype=torch.long)


if __name__ == "__main__":
    import sys
    extract_sonic_weights(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_CKPT)
    print(f"wrote {DEFAULT_CKPT if len(sys.argv) < 3 else sys.argv[2]}")
