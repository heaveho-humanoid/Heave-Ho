"""Frozen NVIDIA SONIC (sonic_release, G1 29-DoF) base policy as a sim2real observation term.

Mirrors HDMI's `active_adaptation/envs/mdp/observations/common.py::sonic_base_action` (validated there
against SONIC's own eval dumps) so the same policy_config drives sim2sim and the real robot:

  * runs the official ONNX encoder (g1) -> decoder (g1_dyn) on CPU each 20 ms step
  * motion reference = HDMI motion.npz (meta.json + motion.npz), frames t + [0, 5, ..., 45]
  * 10-step proprio history oldest->newest; on reset all rows = current state, actions = 0
  * output modes
      "sonic_raw": clip(raw, +-20) in SONIC joint order (29). Use with a policy_config whose
                   policy_joint_names / action_scale / default_joint_pos are SONIC's, so
                   q_target = SONIC_default + clip(raw)*SONIC_scale is exactly SONIC's PD target.
      "hdmi":      HDMI action units for env.policy_joint_names (residual deployment:
                   q_target = hdmi_default + (base + residual) * hdmi_scale).
  * last_action_mode
      "own":       action history = SONIC's own raw output (SONIC-native; pure-SONIC deployment)
      "commanded": action history = the PD target actually commanded last step (data["q_target"]),
                   in SONIC raw units (what the HDMI residual policies were trained with)
  * heading_reinit (SONIC official deploy `UpdateHeadingState`): on reset the reference motion is re-anchored
    to the robot's current heading, q_align = yaw(q_robot_0) * yaw(q_ref[t0])^-1, and every reference pelvis
    quaternion is pre-multiplied by q_align. The robot can start facing any direction; the IMU yaw zero is
    irrelevant as long as it is consistent over the episode. Needs a quaternion WITH yaw from the state
    source (real IMU gives one; the sim bridge now forwards the full root quaternion).
"""
from typing import Any, Dict

import numpy as np
import onnxruntime as ort

from .base import Observation
from rl_policy.utils.motion import MotionDataset
from utils.math import quat_rotate_inverse_numpy, yaw_quat

# G1 IsaacLab joint order (interleaved by tree depth) = SONIC's policy order
SONIC_JOINT_NAMES = [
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
]
# JointPositionActionCfg scale = 0.25 * effort_limit / stiffness (G1_CYLINDER_MODEL_12_DEX_CFG)
SONIC_ACTION_SCALE = np.array([
    0.350656, 0.350656, 0.547522, 0.350656, 0.350656, 0.438575,
    0.547522, 0.547522, 0.438575, 0.350656, 0.350656, 0.438575,
    0.438575, 0.438575, 0.438575, 0.438575, 0.438575, 0.438575,
    0.438575, 0.438575, 0.438575, 0.438575, 0.438575, 0.438575,
    0.438575, 0.074502, 0.074502, 0.074502, 0.074502,
], dtype=np.float32)
SONIC_ACTION_CLIP = 20.0
# robot.data.default_joint_pos of SONIC's training articulation (SONIC order)
SONIC_DEFAULT_JOINT_POS = np.array([
    -0.30229777, -0.30530816, -0.00686729, 0.00280379, -0.00243339, 0.00358370,
     0.00445290, -0.00731790, 0.00708873, 0.66864360, 0.67684877, 0.19552255,
     0.19778918, -0.36399716, -0.36082223, 0.20021070, -0.20745973, -0.00087013,
     0.00299194, 0.00416982, 0.00841732, 0.59758680, 0.60063344, 0.00821975,
     0.00927089, 0.00925250, -0.00554553, -0.00469739, 0.00147523,
], dtype=np.float32)
SONIC_FUTURE_OFFSETS = np.arange(10) * 5      # 0.1 s stride @ 50 fps, includes the current frame
SONIC_HISTORY_LEN = 10
SONIC_ENC_IN, SONIC_DEC_IN = 1762, 994


def _quat_inv_wxyz(q):
    o = q.copy(); o[..., 1:] *= -1
    return o


def _quat_mul_wxyz(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def _quat_to_rot6d_wxyz(q):
    """First two columns of R(q), row-major -> (..., 6): [R00,R01,R10,R11,R20,R21]."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z),
        2 * (x * z - w * y),     2 * (y * z + w * x),
    ], -1)


class sonic_base_action(Observation):
    def __init__(self, env, motion_path: str | None = None,
                 encoder_path: str = "checkpoints/SONIC/model_encoder.onnx",
                 decoder_path: str = "checkpoints/SONIC/model_decoder.onnx",
                 output: str = "hdmi", last_action_mode: str = "commanded",
                 hold_last_frame: bool = False, heading_reinit: bool = True, **kwargs):
        """Defaults match an HDMI export (`sonic_base_action: {}` in policy_config): motion_path falls back to the
        bundle's per-agent policy_config["motion_path"], output in HDMI action units for env.policy_joint_names,
        action history = commanded PD target (ResMimic semantics the residual policy was trained with), and the
        motion clock loops like every other `_motion_obs` term so all obs groups stay on the same frame.
        A pure-SONIC deployment would set output=sonic_raw, last_action_mode=own, hold_last_frame=True."""
        super().__init__(env, **kwargs)
        if motion_path is None:
            motion_path = env.policy_config["motion_path"]
        assert output in ("sonic_raw", "hdmi"), output
        assert last_action_mode in ("own", "commanded"), last_action_mode
        self.output, self.last_action_mode, self.hold_last_frame = output, last_action_mode, hold_last_frame
        self.heading_reinit = heading_reinit
        self.encoder = ort.InferenceSession(encoder_path, providers=["CPUExecutionProvider"])
        self.decoder = ort.InferenceSession(decoder_path, providers=["CPUExecutionProvider"])

        # robot state (state_processor order = policy_config.isaac_joint_names) -> SONIC order
        sp = self.state_processor
        self.perm = np.array([sp.joint_names.index(n) for n in SONIC_JOINT_NAMES])
        # motion reference
        self.motion = MotionDataset.create_from_path(motion_path)
        assert self.motion.num_motions == 1, "one motion per bundle"
        self.perm_motion = np.array([self.motion.joint_names.index(n) for n in SONIC_JOINT_NAMES])
        self.pelvis_idx = self.motion.body_names.index("pelvis")
        self.motion_length = self.motion.num_steps
        self.motion_ids = np.array([0])
        self.t = np.array([0])
        # HDMI-unit output (residual deployment)
        if self.output == "hdmi":
            self.ctrl_in_sonic = np.array([SONIC_JOINT_NAMES.index(n) for n in env.policy_joint_names])
            self.hdmi_default_ctrl = env.default_dof_angles[env.controlled_joint_indices].astype(np.float32)
            self.hdmi_scale = env.action_scale.astype(np.float32)

        H = SONIC_HISTORY_LEN
        self.ang_h, self.grav_h = np.zeros((H, 3), np.float32), np.zeros((H, 3), np.float32)
        self.jpos_h, self.jvel_h, self.act_h = (np.zeros((H, 29), np.float32) for _ in range(3))
        self._own_raw = np.zeros(29, np.float32)
        self._gravity = np.array([0.0, 0.0, -1.0])
        self.reset()

    # --- robot state in SONIC conventions --------------------------------------------------
    def _state(self):
        sp = self.state_processor
        quat = np.asarray(sp.root_quat_b, dtype=np.float64)                                    # wxyz
        grav = quat_rotate_inverse_numpy(quat[None], self._gravity[None]).squeeze(0)
        return (np.asarray(sp.root_ang_vel_b, np.float32), grav.astype(np.float32),
                np.asarray(sp.joint_pos, np.float32)[self.perm], np.asarray(sp.joint_vel, np.float32)[self.perm])

    def _commanded_raw(self, data: Dict[str, Any]) -> np.ndarray:
        q_target = data.get("q_target", None)
        if q_target is None:
            return np.zeros(29, np.float32)
        return ((np.asarray(q_target, np.float32)[self.perm] - SONIC_DEFAULT_JOINT_POS) / SONIC_ACTION_SCALE)

    # --- Observation API -------------------------------------------------------------------
    def reset(self):
        self.t[:] = 0
        self._first = True
        self.act_h[:] = 0.0
        self._own_raw[:] = 0.0
        self.q_align = np.array([1.0, 0.0, 0.0, 0.0], np.float32)

    def _reinit_heading(self):
        """q_align = yaw(robot now) * yaw(ref at t)^-1  (SONIC deploy: init_heading * data_heading_inv)."""
        q_robot = np.asarray(self.state_processor.root_quat_b, np.float64)
        q_ref0 = self.motion.get_slice(self.motion_ids, self.t, np.array([0])).body_quat_w[0, 0, self.pelvis_idx].astype(np.float64)
        self.q_align = _quat_mul_wxyz(yaw_quat(q_robot), _quat_inv_wxyz(yaw_quat(q_ref0))).astype(np.float32)

    def update(self, data: Dict[str, Any]) -> None:
        ang, grav, jpos, jvel = self._state()
        if self._first:                       # SONIC reset semantics: history = current state, actions 0
            self.ang_h[:], self.grav_h[:], self.jpos_h[:], self.jvel_h[:] = ang, grav, jpos, jvel
            self.act_h[:] = 0.0
            if self.heading_reinit:
                self._reinit_heading()
            self._first = False
        else:
            for buf, v in ((self.ang_h, ang), (self.grav_h, grav), (self.jpos_h, jpos), (self.jvel_h, jvel)):
                buf[:-1] = buf[1:]; buf[-1] = v
            last = self._own_raw if self.last_action_mode == "own" else self._commanded_raw(data)
            self.act_h[:-1] = self.act_h[1:]; self.act_h[-1] = last
        if not data.get("paused", False):     # same clock as rl_policy/observations/motion.py::_motion_obs
            nxt = self.t[0] + 1
            self.t[0] = min(nxt, self.motion_length - 1) if self.hold_last_frame else nxt % self.motion_length

    def compute(self) -> np.ndarray:
        fd = self.motion.get_slice(self.motion_ids, self.t, SONIC_FUTURE_OFFSETS)          # [1, 10, ...]
        ref_jpos = fd.joint_pos[0][:, self.perm_motion].astype(np.float32)                 # (10, 29)
        ref_jvel = fd.joint_vel[0][:, self.perm_motion].astype(np.float32)
        ref_pelvis_quat = fd.body_quat_w[0][:, self.pelvis_idx].astype(np.float32)         # (10, 4) wxyz
        if self.heading_reinit:
            ref_pelvis_quat = _quat_mul_wxyz(np.tile(self.q_align, (10, 1)), ref_pelvis_quat)  # re-anchor to robot heading
        robot_quat = np.asarray(self.state_processor.root_quat_b, np.float32)

        enc_in = np.zeros((1, SONIC_ENC_IN), np.float32)
        enc_in[0, 0] = 0.0                                   # encoder index scalar (g1)
        enc_in[0, 1:4] = (1.0, 0.0, 0.0)                     # encoder one-hot (g1)
        enc_in[0, 4:294] = ref_jpos.reshape(-1)              # command_multi_future: jpos frames 0..9
        enc_in[0, 294:584] = ref_jvel.reshape(-1)            #                       jvel frames 0..9
        q_diff = _quat_mul_wxyz(_quat_inv_wxyz(np.tile(robot_quat, (10, 1))), ref_pelvis_quat)
        enc_in[0, 601:661] = _quat_to_rot6d_wxyz(q_diff).reshape(-1)
        tokens = self.encoder.run(["encoded_tokens"], {"obs_dict": enc_in})[0]            # (1, 64)

        proprio = np.concatenate([
            self.ang_h.reshape(-1),
            (self.jpos_h - SONIC_DEFAULT_JOINT_POS[None]).reshape(-1),
            self.jvel_h.reshape(-1),
            self.act_h.reshape(-1),
            self.grav_h.reshape(-1),
        ]).astype(np.float32)                                                             # (930,)
        dec_in = np.concatenate([tokens, proprio[None]], -1).astype(np.float32)          # (1, 994)
        raw = self.decoder.run(["action"], {"obs_dict": dec_in})[0][0].astype(np.float32) # (29,)
        self._own_raw = raw

        if self.output == "sonic_raw":
            return np.clip(raw, -SONIC_ACTION_CLIP, SONIC_ACTION_CLIP)
        target = SONIC_DEFAULT_JOINT_POS + np.clip(raw, -SONIC_ACTION_CLIP, SONIC_ACTION_CLIP) * SONIC_ACTION_SCALE
        return (target[self.ctrl_in_sonic] - self.hdmi_default_ctrl) / self.hdmi_scale
