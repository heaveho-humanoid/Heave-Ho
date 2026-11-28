from active_adaptation.envs.mdp.commands.hdmi.command import RobotTracking, RobotObjectTracking
from active_adaptation.envs.mdp.base import Reward as BaseReward

from typing import List, Dict, Tuple
from omegaconf import DictConfig, ListConfig
from isaaclab.utils.string import resolve_matching_names, resolve_matching_names_values
from isaaclab.utils.math import quat_apply_inverse, quat_mul, quat_conjugate, axis_angle_from_quat, yaw_quat, matrix_from_quat

import numpy as np
import torch
from rich import print as rprint


TrackReward = BaseReward[RobotTracking]


class _tracking_keypoint(TrackReward):
    def __init__(self, body_names: List[str] | str | None = None, sigma: float = 0.03, tolerance: float | Dict[str, float] = 0.0, **kwargs):
        super().__init__(**kwargs)
        if body_names is None:
            body_names = self.command_manager.tracking_keypoint_names

        self.sigma = sigma
        body_indices_motion, matched_names_motion = resolve_matching_names(body_names, self.command_manager.tracking_keypoint_names)
        # Use first asset for name resolution (all agents have same body structure)
        body_indices_asset, matched_names_asset = resolve_matching_names(body_names, self.command_manager.assets[0].body_names)

        matched_names = set(matched_names_motion) & set(matched_names_asset)
        assert set(matched_names) == set(matched_names_motion) == set(matched_names_asset), "body names in motion dataset and robot not matched"
        assert set(matched_names) <= set(self.command_manager.tracking_keypoint_names), "Some body names in motion dataset not found in tracking body names"

        self.body_indices_motion = []
        # Per-agent body indices
        self.body_indices_asset_list: List[List[int]] = [[] for _ in range(self.num_agents)]
        self.body_names = list(sorted(matched_names))
        self.num_bodies = len(self.body_names)
        for body_name in self.body_names:
            body_idx_motion = self.command_manager.tracking_keypoint_names.index(body_name)
            self.body_indices_motion.append(body_idx_motion)
            for agent_idx in range(self.num_agents):
                body_idx_asset = self.command_manager.assets[agent_idx].body_names.index(body_name)
                self.body_indices_asset_list[agent_idx].append(body_idx_asset)

        self.tolerance = torch.zeros(len(self.body_names), device=self.device)
        if isinstance(tolerance, float):
            self.tolerance[:] = tolerance
        elif isinstance(tolerance, DictConfig):
            tolerance = dict(tolerance)
            tolerance_indices, tolerance_names, tolerance_values = resolve_matching_names_values(tolerance, self.body_names)
            self.tolerance[tolerance_indices] = torch.tensor(tolerance_values, device=self.device)
        else:
            raise ValueError(f"Invalid tolerance type: {type(tolerance)}")

    def compute(self):
        raise NotImplementedError

class keypoint_pos_tracking_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_pos_asset = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            body_pos_motion = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]
            diff = body_pos_motion - body_pos_asset
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)

class keypoint_pos_tracking_local_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_pos_asset = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            body_pos_motion = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]

            root_pos_asset = self.command_manager.robot_root_pos_w_list[agent_idx].clone()
            root_pos_motion = self.command_manager.ref_root_pos_w_list[agent_idx].clone()
            root_quat_asset = self.command_manager.robot_root_quat_w_list[agent_idx]
            root_quat_motion = self.command_manager.ref_root_quat_w_list[agent_idx]

            root_pos_asset[..., 2] = 0.0
            root_pos_motion[..., 2] = 0.0
            root_quat_asset = yaw_quat(root_quat_asset)
            root_quat_motion = yaw_quat(root_quat_motion)

            root_pos_asset = root_pos_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_pos_motion = root_pos_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_asset = root_quat_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_motion = root_quat_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)

            body_pos_asset_relative = quat_apply_inverse(root_quat_asset, body_pos_asset - root_pos_asset)
            body_pos_motion_relative = quat_apply_inverse(root_quat_motion, body_pos_motion - root_pos_motion)

            diff = body_pos_motion_relative - body_pos_asset_relative
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)

    def debug_draw(self):
        # Debug draw for first agent only
        agent_idx = 0
        body_pos_asset = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
        body_pos_motion = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]

        root_pos_asset = self.command_manager.robot_root_pos_w_list[agent_idx].clone()
        root_pos_motion = self.command_manager.ref_root_pos_w_list[agent_idx].clone()
        root_quat_asset = self.command_manager.robot_root_quat_w_list[agent_idx]
        root_quat_motion = self.command_manager.ref_root_quat_w_list[agent_idx]

        root_pos_asset[..., 2] = 0.0
        root_pos_motion[..., 2] = 0.0
        root_quat_asset = yaw_quat(root_quat_asset)
        root_quat_motion = yaw_quat(root_quat_motion)

        root_pos_asset = root_pos_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
        root_pos_motion = root_pos_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)
        root_quat_asset = root_quat_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
        root_quat_motion = root_quat_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)

        body_pos_asset_relative = quat_apply_inverse(root_quat_asset, body_pos_asset - root_pos_asset)
        body_pos_motion_relative = quat_apply_inverse(root_quat_motion, body_pos_motion - root_pos_motion)

class keypoint_pos_error(_tracking_keypoint):
    def compute(self):
        errors = []
        for agent_idx in range(self.num_agents):
            body_pos_asset = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            body_pos_motion = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]
            diff = body_pos_motion - body_pos_asset
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent error: [num_physical_envs, 1]
            errors.append(error.mean(dim=1).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(errors, dim=0)

class keypoint_pos_error_local(_tracking_keypoint):
    def compute(self):
        errors = []
        for agent_idx in range(self.num_agents):
            body_pos_asset = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            body_pos_motion = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]

            root_pos_asset = self.command_manager.robot_root_pos_w_list[agent_idx].clone()
            root_pos_motion = self.command_manager.ref_root_pos_w_list[agent_idx].clone()
            root_quat_asset = self.command_manager.robot_root_quat_w_list[agent_idx]
            root_quat_motion = self.command_manager.ref_root_quat_w_list[agent_idx]

            root_pos_asset[..., 2] = 0.0
            root_pos_motion[..., 2] = 0.0
            root_quat_asset = yaw_quat(root_quat_asset)
            root_quat_motion = yaw_quat(root_quat_motion)

            root_pos_asset = root_pos_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_pos_motion = root_pos_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_asset = root_quat_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_motion = root_quat_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)

            body_pos_asset_relative = quat_apply_inverse(root_quat_asset, body_pos_asset - root_pos_asset)
            body_pos_motion_relative = quat_apply_inverse(root_quat_motion, body_pos_motion - root_pos_motion)

            diff = body_pos_motion_relative - body_pos_asset_relative
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent error: [num_physical_envs, 1]
            errors.append(error.mean(dim=1).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(errors, dim=0)


class keypoint_ori_tracking_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_ori_asset = self.command_manager.assets[agent_idx].data.body_quat_w[:, self.body_indices_asset_list[agent_idx]]
            body_ori_motion = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]
            diff = quat_mul(quat_conjugate(body_ori_motion), body_ori_asset)
            # shape: [num_physical_envs, num_tracking_bodies, 4]
            error = torch.norm(axis_angle_from_quat(diff), dim=-1)
            error = (error - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)
    
class keypoint_ori_tracking_local_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_ori_asset = self.command_manager.assets[agent_idx].data.body_quat_w[:, self.body_indices_asset_list[agent_idx]]
            body_ori_motion = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]

            root_quat_asset = self.command_manager.robot_root_quat_w_list[agent_idx]
            root_quat_motion = self.command_manager.ref_root_quat_w_list[agent_idx]

            root_quat_asset = yaw_quat(root_quat_asset)
            root_quat_motion = yaw_quat(root_quat_motion)

            root_quat_asset = root_quat_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_motion = root_quat_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)

            body_ori_asset_relative = quat_mul(quat_conjugate(root_quat_asset), body_ori_asset)
            body_ori_motion_relative = quat_mul(quat_conjugate(root_quat_motion), body_ori_motion)

            diff = quat_mul(quat_conjugate(body_ori_motion_relative), body_ori_asset_relative)
            # shape: [num_physical_envs, num_tracking_bodies, 4]
            error = torch.norm(axis_angle_from_quat(diff), dim=-1)
            error = (error - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)

class keypoint_ori_error(_tracking_keypoint):
    def compute(self):
        errors = []
        for agent_idx in range(self.num_agents):
            body_ori_asset = self.command_manager.assets[agent_idx].data.body_quat_w[:, self.body_indices_asset_list[agent_idx]]
            body_ori_motion = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]
            diff = quat_mul(quat_conjugate(body_ori_motion), body_ori_asset)
            # shape: [num_physical_envs, num_tracking_bodies, 4]
            error = torch.norm(axis_angle_from_quat(diff), dim=-1)
            error = (error - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent error: [num_physical_envs, 1]
            errors.append(error.mean(dim=1).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(errors, dim=0)
    
class keypoint_ori_error_local(_tracking_keypoint):
    def compute(self):
        errors = []
        for agent_idx in range(self.num_agents):
            body_ori_asset = self.command_manager.assets[agent_idx].data.body_quat_w[:, self.body_indices_asset_list[agent_idx]]
            body_ori_motion = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]

            root_quat_asset = self.command_manager.robot_root_quat_w_list[agent_idx]
            root_quat_motion = self.command_manager.ref_root_quat_w_list[agent_idx]

            root_quat_asset = yaw_quat(root_quat_asset)
            root_quat_motion = yaw_quat(root_quat_motion)

            root_quat_asset = root_quat_asset.unsqueeze(1).expand(-1, self.num_bodies, -1)
            root_quat_motion = root_quat_motion.unsqueeze(1).expand(-1, self.num_bodies, -1)

            body_ori_asset_relative = quat_mul(quat_conjugate(root_quat_asset), body_ori_asset)
            body_ori_motion_relative = quat_mul(quat_conjugate(root_quat_motion), body_ori_motion)

            diff = quat_mul(quat_conjugate(body_ori_motion_relative), body_ori_asset_relative)
            # shape: [num_physical_envs, num_tracking_bodies, 4]
            error = torch.norm(axis_angle_from_quat(diff), dim=-1)
            error = (error - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent error: [num_physical_envs, 1]
            errors.append(error.mean(dim=1).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(errors, dim=0)

class keypoint_lin_vel_tracking_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_lin_vel_asset = self.command_manager.assets[agent_idx].data.body_com_lin_vel_w[:, self.body_indices_asset_list[agent_idx]]
            body_lin_vel_motion = self.command_manager.ref_body_lin_vel_w_list[agent_idx][:, self.body_indices_motion]
            diff = body_lin_vel_motion - body_lin_vel_asset
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)


class keypoint_ang_vel_tracking_product(_tracking_keypoint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            body_ang_vel_asset = self.command_manager.assets[agent_idx].data.body_com_ang_vel_w[:, self.body_indices_asset_list[agent_idx]]
            body_ang_vel_motion = self.command_manager.ref_body_ang_vel_w_list[agent_idx][:, self.body_indices_motion]
            diff = body_ang_vel_motion - body_ang_vel_asset
            # shape: [num_physical_envs, num_tracking_bodies, 3]
            error = (diff.norm(dim=-1) - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_bodies]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)

# corners of the G1 foot collision box (0.17 x 0.05 x 0.01 at (0.035, 0, -0.03) in ankle_roll_link)
G1_SOLE_POINTS = ((0.12, 0.025, -0.035), (0.12, -0.025, -0.035), (-0.05, 0.025, -0.035), (-0.05, -0.025, -0.035))


def _lowest_sole_z(data, ids, sole_points):
    """World z of the lowest sole corner of each foot body: [N, num_feet]."""
    rot_z = matrix_from_quat(data.body_link_quat_w[:, ids])[..., 2, :]   # world-z row of each foot rotation
    return (data.body_link_pos_w[:, ids, 2:3] + rot_z @ sole_points.T).min(dim=-1).values


def _yaw(q):
    return torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def _feet_offset_xy(pos, root_quat):
    """Left-minus-right foot offset [N, 2] in the pelvis-yaw frame (z dropped). pos: [N, 2, 3]."""
    d = pos[:, 0] - pos[:, 1]
    return quat_apply_inverse(yaw_quat(root_quat), torch.cat([d[:, :2], torch.zeros_like(d[:, :1])], dim=-1))[:, :2]


class ref_feet_contact(_tracking_keypoint):
    """Gait-clock style contact schedule priced every step, with the clock read from the reference:
    a reference foot should be in the air if it moves faster than v_thres (soft over v_width) OR sits higher than the
    other foot by h_thres (soft over h_width, catches a lifted foot held still); otherwise it should be planted.
    Penalty per foot = swing_weight * loaded-while-swinging + stance_weight * airborne-while-planted
                     + height_weight * want_swing * clamp(1 - foot height above the other foot / swing_height, 0, 1).
    A reference foot that glides along the floor reads as swinging, so the policy is pushed to lift it; the height term
    (off by default) also prices a swing that only skims the floor, every step of the swing. Foot height is the lowest
    sole corner (sole_points, foot frame), so lifting the heel while the toe stays down does not count.
    clean_schedule: instead, swing = ref foot speed > v_thres only (a lifted but still ref foot may stay planted), at most
    one foot (the higher ref foot) swings at a time, stance gaps < min_gap s inside a swing are filled and swings
    < min_swing s dropped; precomputed per dataset frame from the whole reference. swing_tolerance: within that many
    seconds before / after a swing the foot is free (no swing or stance penalty), so the step timing may shift."""
    def __init__(self, v_thres: float = 0.10, v_width: float = 0.05, h_thres: float = 0.02, h_width: float = 0.01,
                 force_thres: float = 1.0, swing_weight: float = 1.0, stance_weight: float = 0.5,
                 swing_height: float = 0.06, height_weight: float = 0.0,
                 sole_points: List[List[float]] = G1_SOLE_POINTS,
                 clean_schedule: bool = False, min_swing: float = 0.15, min_gap: float = 0.10, swing_tolerance: float = 0.0,
                 **kwargs):
        super().__init__(**kwargs)
        assert self.num_bodies == 2, f"ref_feet_contact expects exactly 2 feet, got {self.body_names}"
        self.v_thres, self.v_width, self.h_thres, self.h_width = v_thres, v_width, h_thres, h_width
        self.force_thres, self.swing_weight, self.stance_weight = force_thres, swing_weight, stance_weight
        self.swing_height, self.height_weight = swing_height, height_weight
        self.sole_points = torch.tensor([list(p) for p in sole_points], dtype=torch.float32, device=self.device)
        self.contact_sensor_list = [self.env.scene[f"contact_forces_{i}"] for i in range(self.num_agents)]
        ids, names = self.contact_sensor_list[0].find_bodies(self.body_names, preserve_order=True)
        assert names == self.body_names, (names, self.body_names)
        self.sensor_body_ids = torch.tensor(ids, device=self.device)
        rprint(f"[green][ref_feet_contact][/green] feet={self.body_names} swing if ref foot speed > {v_thres}+-{v_width} m/s "
               f"or {h_thres}+-{h_width} m above the other foot; contact if force > {force_thres} N; "
               f"swing_w={swing_weight} stance_w={stance_weight} swing_height={swing_height} m height_w={height_weight} "
               f"(height at lowest of {len(sole_points)} sole points {[list(p) for p in sole_points]})")
        self.clean_schedule = clean_schedule
        if clean_schedule:
            self.swing_table, self.free_table, self.speed_table = zip(*[self._build_schedule(a, min_swing, min_gap, swing_tolerance)
                                                                        for a in range(self.num_agents)])
            self._table_checked = False

    def _build_schedule(self, agent_idx, min_swing, min_gap, swing_tolerance):
        """Per dataset frame want_swing [frames, 2] (0/1), free [frames, 2] (0/1: within swing_tolerance s of a swing,
        neither penalty applies) and ref foot speed [frames, 2] for the index check."""
        ds = self.command_manager.datasets[agent_idx]; ids = [ds.body_names.index(n) for n in self.body_names]
        v = ds.data.body_lin_vel_w[:, ids, :2].norm(dim=-1).cpu().numpy(); z = ds.data.body_pos_w[:, ids, 2].cpu().numpy()
        dt = self.env.step_dt; n_on, n_gap = int(round(min_swing / dt)), int(round(min_gap / dt))
        raw = v > self.v_thres; sw = raw.copy()
        both = sw.all(1); lower = np.argmin(z, 1); sw[both, lower[both]] = False          # one swinging foot: the higher one

        def runs(m):
            x = np.r_[0, m.astype(np.int8), 0]; return zip(np.flatnonzero(np.diff(x) == 1), np.flatnonzero(np.diff(x) == -1))
        for s0, e0 in zip(ds.starts.tolist(), ds.ends.tolist()):                       # per motion, never across motions
            for f in (0, 1):
                m = sw[s0:e0, f]
                for a, b in list(runs(~m)):
                    if a > 0 and b < len(m) and b - a < n_gap: m[a:b] = True
                for a, b in list(runs(m)):
                    if b - a < n_on: m[a:b] = False
        n_tol = int(round(swing_tolerance / dt)); free = np.zeros_like(sw)
        for s0, e0 in zip(ds.starts.tolist(), ds.ends.tolist()):
            for f in (0, 1):
                for a, b in list(runs(sw[s0:e0, f])):
                    free[s0 + max(a - n_tol, 0):s0 + a, f] = True; free[s0 + b:min(s0 + b + n_tol, e0), f] = True
        free &= ~sw
        old = np.maximum(np.clip((v - self.v_thres) / self.v_width, 0, 1), np.clip((z - z.min(1, keepdims=True) - self.h_thres) / self.h_width, 0, 1)) > 0.5
        nsw = lambda m: sum(len(list(runs(m[:, f]))) for f in (0, 1))
        rprint(f"[green][ref_feet_contact][/green] agent{agent_idx} clean schedule over {len(v)} frames: swing frames {sw.mean()*100:.1f}% "
               f"(old rule {old.mean()*100:.1f}%), swings {nsw(sw)} (old {nsw(old)}), both-feet-swing frames {sw.all(1).mean()*100:.2f}% "
               f"(old {old.all(1).mean()*100:.2f}%), longest swing {max((b - a for f in (0, 1) for a, b in runs(sw[:, f])), default=0) * dt:.2f} s "
               f"(old {max((b - a for f in (0, 1) for a, b in runs(old[:, f])), default=0) * dt:.2f} s), free (tolerance {swing_tolerance} s) {free.mean()*100:.1f}%")
        return (torch.tensor(sw, dtype=torch.float32, device=self.device), torch.tensor(free, dtype=torch.float32, device=self.device),
                torch.tensor(v, device=self.device))

    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            ref_v = self.command_manager.ref_body_lin_vel_w_list[agent_idx][:, self.body_indices_motion, :2].norm(dim=-1)
            ref_z = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion, 2]
            ref_h = ref_z - ref_z.min(dim=1, keepdim=True).values
            if self.clean_schedule:
                idx = self.command_manager.ref_frame_idx
                if not self._table_checked:   # table rows must be the frames the ref_*_list were read from
                    assert torch.allclose(self.speed_table[agent_idx][idx], ref_v, atol=1e-4), "ref_frame_idx does not match the reference"
                    self._table_checked = agent_idx == self.num_agents - 1
                want_swing = self.swing_table[agent_idx][idx]; free = self.free_table[agent_idx][idx]
            else:
                want_swing = torch.maximum(((ref_v - self.v_thres) / self.v_width).clamp(0.0, 1.0),
                                           ((ref_h - self.h_thres) / self.h_width).clamp(0.0, 1.0))
                free = torch.zeros_like(want_swing)
            frc = self.contact_sensor_list[agent_idx].data.net_forces_w[:, self.sensor_body_ids].norm(dim=-1)
            loaded = (frc > self.force_thres).float()
            penalty = self.swing_weight * want_swing * loaded + self.stance_weight * (1.0 - want_swing - free) * (1.0 - loaded)
            if self.height_weight > 0:
                foot_z = _lowest_sole_z(self.command_manager.assets[agent_idx].data, self.body_indices_asset_list[agent_idx], self.sole_points)
                foot_h = foot_z - foot_z.min(dim=1, keepdim=True).values
                penalty = penalty + self.height_weight * want_swing * (1.0 - foot_h / self.swing_height).clamp(0.0, 1.0)
            rewards.append(-penalty.sum(dim=1, keepdim=True))
        return torch.cat(rewards, dim=0)


class _ref_double_support(_tracking_keypoint):
    """Base for step-close stance terms on the two feet: active only while both reference feet are planted
    (speed <= v_thres and within z_tol of their rest height), precomputed per dataset frame."""
    def __init__(self, v_thres: float = 0.10, z_tol: float = 0.01, **kwargs):
        super().__init__(**kwargs)
        assert self.num_bodies == 2, f"{type(self).__name__} expects exactly 2 feet, got {self.body_names}"
        self.ds_table = []
        for a in range(self.num_agents):
            ds = self.command_manager.datasets[a]; ids = [ds.body_names.index(n) for n in self.body_names]
            v = ds.data.body_lin_vel_w[:, ids, :2].norm(dim=-1); z = ds.data.body_pos_w[:, ids, 2]
            rest = torch.quantile(z.float(), 0.05, dim=0)
            self.ds_table.append(((v <= v_thres) & (z < rest + z_tol)).all(dim=1).to(self.device))
            rprint(f"[green][{type(self).__name__}][/green] agent{a}: reference double support in {self.ds_table[-1].float().mean()*100:.1f}% "
                   f"of {len(v)} frames (feet {self.body_names}, rest z {rest.tolist()})")

    def _double_support(self, agent_idx):
        return self.ds_table[agent_idx][self.command_manager.ref_frame_idx].float()


class stance_feet_rel_pos(_ref_double_support):
    """Step-close: in reference double support, the left-minus-right foot offset (xy, pelvis-yaw frame) should match the
    reference, i.e. the moving foot closes back to the stance and the feet never cross. exp(-|err| / sigma), 0 otherwise."""
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            data = self.command_manager.assets[agent_idx].data; ids = self.body_indices_asset_list[agent_idx]
            ref_pos = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]
            err = (_feet_offset_xy(data.body_link_pos_w[:, ids], data.root_link_quat_w)
                   - _feet_offset_xy(ref_pos, self.command_manager.ref_root_quat_w_list[agent_idx])).norm(dim=-1)
            rewards.append((torch.exp(-err / self.sigma) * self._double_support(agent_idx)).unsqueeze(1))
        return torch.cat(rewards, dim=0)


class stance_feet_rel_yaw(_ref_double_support):
    """Step-close: in reference double support, each foot's yaw relative to the pelvis heading should match the reference
    (no toe-out / toe-in). exp(-mean |err| / sigma), 0 otherwise."""
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            data = self.command_manager.assets[agent_idx].data; ids = self.body_indices_asset_list[agent_idx]
            rel = _wrap(_yaw(data.body_link_quat_w[:, ids]) - _yaw(data.root_link_quat_w)[:, None])
            ref_rel = _wrap(_yaw(self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion])
                            - _yaw(self.command_manager.ref_root_quat_w_list[agent_idx])[:, None])
            err = _wrap(rel - ref_rel).abs().mean(dim=1)
            rewards.append((torch.exp(-err / self.sigma) * self._double_support(agent_idx)).unsqueeze(1))
        return torch.cat(rewards, dim=0)


class moving_feet_clearance(_tracking_keypoint):
    """A policy foot that moves horizontally (speed > v_thres, soft over v_width) must have its lowest sole corner
    target_height above the other foot's; penalty = sum over feet of moving * clamp(1 - height / target_height, 0, 1).
    Uses the policy's own feet only (no reference timing): catches dragging / skimming whenever it happens."""
    def __init__(self, v_thres: float = 0.10, v_width: float = 0.10, target_height: float = 0.06,
                 sole_points: List[List[float]] = G1_SOLE_POINTS, **kwargs):
        super().__init__(**kwargs)
        assert self.num_bodies == 2, f"moving_feet_clearance expects exactly 2 feet, got {self.body_names}"
        self.v_thres, self.v_width, self.target_height = v_thres, v_width, target_height
        self.sole_points = torch.tensor([list(p) for p in sole_points], dtype=torch.float32, device=self.device)
        rprint(f"[green][moving_feet_clearance][/green] feet={self.body_names} moving if speed > {v_thres}+{v_width} m/s, "
               f"sole must clear {target_height} m above the other foot")

    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            data = self.command_manager.assets[agent_idx].data; ids = self.body_indices_asset_list[agent_idx]
            moving = ((data.body_com_lin_vel_w[:, ids, :2].norm(dim=-1) - self.v_thres) / self.v_width).clamp(0.0, 1.0)
            foot_z = _lowest_sole_z(data, ids, self.sole_points); foot_h = foot_z - foot_z.min(dim=1, keepdim=True).values
            rewards.append(-(moving * (1.0 - foot_h / self.target_height).clamp(0.0, 1.0)).sum(dim=1, keepdim=True))
        return torch.cat(rewards, dim=0)


class root_height_tracking(TrackReward):
    """Pelvis height vs the reference (the squat depth of lift / putdown once the lower body is only weakly tracked)."""
    def __init__(self, sigma: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.sigma = sigma

    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            dz = self.command_manager.robot_root_pos_w_list[agent_idx][:, 2] - self.command_manager.ref_root_pos_w_list[agent_idx][:, 2]
            rewards.append(torch.exp(-dz.abs() / self.sigma).unsqueeze(1))
        return torch.cat(rewards, dim=0)


class _tracking_joint(TrackReward):
    def __init__(self, joint_names: List[str] | str | None = None, sigma: float = 0.03, tolerance: float | Dict[str, float] = 0.0, **kwargs):
        super().__init__(**kwargs)
        if joint_names is None:
            joint_names = self.command_manager.tracking_joint_names

        self.sigma = sigma
        # Use first asset for name resolution (all agents have same joint structure)
        joint_indices_asset, matched_names_asset = resolve_matching_names(joint_names, self.command_manager.assets[0].joint_names)
        joint_indices_motion, matched_names_motion = resolve_matching_names(joint_names, self.command_manager.tracking_joint_names)

        matched_names = set(matched_names_motion) & set(matched_names_asset)
        assert set(matched_names) == set(matched_names_motion) == set(matched_names_asset), "joint names in motion dataset and robot not matched"
        assert set(matched_names) <= set(self.command_manager.tracking_joint_names), "Some joint names in motion dataset not found in tracking joint names"

        self.joint_indices_motion = []
        self.joint_indices_asset_list: List[List[int]] = [[] for _ in range(self.num_agents)]
        self.joint_names = list(sorted(matched_names))
        for joint_name in self.joint_names:
            joint_idx_motion = self.command_manager.tracking_joint_names.index(joint_name)
            self.joint_indices_motion.append(joint_idx_motion)
            for agent_idx in range(self.num_agents):
                joint_idx_asset = self.command_manager.assets[agent_idx].joint_names.index(joint_name)
                self.joint_indices_asset_list[agent_idx].append(joint_idx_asset)

        self.tolerance = torch.zeros(len(self.joint_names), device=self.env.device)
        if isinstance(tolerance, float):
            self.tolerance[:] = tolerance
        elif isinstance(tolerance, DictConfig):
            tolerance = dict(tolerance)
            tolerance_indices, tolerance_names, tolerance_values = resolve_matching_names_values(tolerance, matched_names_motion)
            self.tolerance[tolerance_indices] = torch.tensor(tolerance_values, device=self.env.device)
        else:
            raise ValueError(f"Invalid tolerance type: {type(tolerance)}")

class joint_pos_tracking_product(_tracking_joint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            joint_pos_asset = self.command_manager.assets[agent_idx].data.joint_pos[:, self.joint_indices_asset_list[agent_idx]]
            joint_pos_motion = self.command_manager.ref_joint_pos_list[agent_idx][:, self.joint_indices_motion]
            diff = joint_pos_motion - joint_pos_asset
            error = (diff.abs() - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_joints]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)


class joint_pos_error(_tracking_joint):
    def compute(self):
        errors = []
        for agent_idx in range(self.num_agents):
            joint_pos_asset = self.command_manager.assets[agent_idx].data.joint_pos[:, self.joint_indices_asset_list[agent_idx]]
            joint_pos_motion = self.command_manager.ref_joint_pos_list[agent_idx][:, self.joint_indices_motion]
            diff = joint_pos_motion - joint_pos_asset
            error = (diff.abs() - self.tolerance).clamp_min(0.0)
            # Per-agent error: [num_physical_envs, 1]
            errors.append(error.mean(dim=1).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(errors, dim=0)


class joint_vel_tracking_product(_tracking_joint):
    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            joint_vel_asset = self.command_manager.assets[agent_idx].data.joint_vel[:, self.joint_indices_asset_list[agent_idx]]
            joint_vel_motion = self.command_manager.ref_joint_vel_list[agent_idx][:, self.joint_indices_motion]
            diff = joint_vel_motion - joint_vel_asset
            error = (diff.abs() - self.tolerance).clamp_min(0.0)
            # shape: [num_physical_envs, num_tracking_joints]
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(torch.exp(- error.mean(dim=1) / self.sigma).unsqueeze(1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)

RobotObjectTrackReward = BaseReward[RobotObjectTracking]


class object_pos_tracking(RobotObjectTrackReward):
    """Object tracking is shared, so same reward for all agents.

    Object is shared across agents, so we repeat the reward for B1 format.
    """
    def __init__(self, sigma: float=0.25, **kwargs):
        super().__init__(**kwargs)
        self.sigma = sigma

    def compute(self):
        ref_object_pos_w = self.command_manager.ref_object_pos_w
        object_pos_w = self.command_manager.object_pos_w
        object_pos_error = (ref_object_pos_w - object_pos_w).norm(dim=-1)
        # shape: [num_physical_envs]
        rew = torch.exp(- object_pos_error / self.sigma).unsqueeze(1)  # [num_physical_envs, 1]
        # Repeat for all agents: B1 format
        return rew.repeat(self.num_agents, 1)  # [num_envs, 1]


class object_ori_tracking(RobotObjectTrackReward):
    """Object tracking is shared, so same reward for all agents.

    Object is shared across agents, so we repeat the reward for B1 format.
    """
    def __init__(self, sigma: float=0.25, **kwargs):
        super().__init__(**kwargs)
        self.sigma = sigma

    def compute(self):
        ref_object_quat_w = self.command_manager.ref_object_quat_w
        object_quat_w = self.command_manager.object_quat_w
        object_diff_quat = quat_mul(quat_conjugate(ref_object_quat_w), object_quat_w)
        object_ori_error = torch.norm(axis_angle_from_quat(object_diff_quat), dim=-1)
        # shape: [num_physical_envs]
        rew = torch.exp(- object_ori_error / self.sigma).unsqueeze(1)  # [num_physical_envs, 1]
        # Repeat for all agents: B1 format
        return rew.repeat(self.num_agents, 1)  # [num_envs, 1]


class eef_contact_exp(RobotObjectTrackReward):
    def __init__(
        self,
        pos_sigma: float=0.1,
        pos_tolerance: float=0.0,
        frc_sigma: float=10.0,
        frc_thres: float | Tuple[float, float, float]=2.0,
        gain: float=1.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.gain = gain
        # Per-agent buffers (use num_physical_envs for buffer size)
        self.eef_pos_error_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_eefs, device=self.device)
            for _ in range(self.num_agents)
        ]
        self.eef_frc_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_eefs, 3, device=self.device)
            for _ in range(self.num_agents)
        ]
        self.in_range_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_eefs, dtype=bool, device=self.device)
            for _ in range(self.num_agents)
        ]

        self.pos_sigma = pos_sigma
        self.pos_tolerance = pos_tolerance

        self.frc_sigma = frc_sigma
        self.frc_thres = frc_thres
        if isinstance(frc_thres, ListConfig):
            self.frc_thres = torch.tensor(frc_thres, device=self.device)

    def update(self):
        for agent_idx in range(self.num_agents):
            self.in_range_list[agent_idx] = self.command_manager.ref_object_contact_list[agent_idx]

            eef_pos_diff = self.command_manager.contact_eef_pos_w_list[agent_idx] - self.command_manager.contact_target_pos_w_list[agent_idx]
            eef_frc = self.command_manager.eef_contact_forces_b_list[agent_idx]

            self.eef_pos_error_list[agent_idx][:] = (eef_pos_diff.norm(dim=-1) - self.pos_tolerance).clamp_min(0.0)
            self.eef_frc_list[agent_idx][:] = eef_frc

    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            if isinstance(self.frc_thres, float):
                contact_frc = (self.eef_frc_list[agent_idx].norm(dim=-1) - self.frc_thres).clamp_max(0.0)
            else:
                contact_frc = (self.eef_frc_list[agent_idx].abs() - self.frc_thres).clamp_max(0.0).mean(dim=-1)

            rew = torch.exp(-self.eef_pos_error_list[agent_idx] / self.pos_sigma) * torch.exp(contact_frc / self.frc_sigma)
            # shape: [num_physical_envs]
            rew = (rew * self.in_range_list[agent_idx].float() * self.gain + 1 - self.in_range_list[agent_idx].float()).mean(dim=-1)
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(rew.unsqueeze(-1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)


class eef_contact_all(RobotObjectTrackReward):
    def __init__(
        self,
        pos_thres: float=0.1,
        frc_thres: float | Tuple[float, float, float]=2.0,
        gain: float=1.0,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.gain = gain
        # Per-agent buffers (use num_physical_envs for buffer size)
        self.eef_pos_error_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, 2, device=self.device)
            for _ in range(self.num_agents)
        ]
        self.eef_frc_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, 2, 3, device=self.device)
            for _ in range(self.num_agents)
        ]
        self.in_range_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, 2, dtype=bool, device=self.device)
            for _ in range(self.num_agents)
        ]

        self.pos_thres = pos_thres
        self.frc_thres = frc_thres
        if isinstance(frc_thres, ListConfig):
            self.frc_thres = torch.tensor(frc_thres, device=self.device)

    def update(self):
        for agent_idx in range(self.num_agents):
            self.in_range_list[agent_idx] = self.command_manager.ref_object_contact_list[agent_idx]

            eef_pos_diff = self.command_manager.contact_eef_pos_w_list[agent_idx] - self.command_manager.contact_target_pos_w_list[agent_idx]
            eef_frc = self.command_manager.eef_contact_forces_b_list[agent_idx]

            self.eef_pos_error_list[agent_idx][:] = eef_pos_diff.norm(dim=-1)
            self.eef_frc_list[agent_idx][:] = eef_frc

    def compute(self):
        rewards = []
        for agent_idx in range(self.num_agents):
            contact_pos = (self.eef_pos_error_list[agent_idx] < self.pos_thres)
            if isinstance(self.frc_thres, float):
                contact_frc = (self.eef_frc_list[agent_idx].norm(dim=-1) >= self.frc_thres)
            else:
                contact_frc = (self.eef_frc_list[agent_idx].abs() >= self.frc_thres).all(dim=-1)

            rew = (contact_pos & contact_frc).float()
            rew = (rew * self.in_range_list[agent_idx].float() * self.gain + 1 - self.in_range_list[agent_idx].float()).mean(dim=-1)
            # Per-agent reward: [num_physical_envs, 1]
            rewards.append(rew.unsqueeze(-1))
        # B1 format: [agent_0_all_envs, agent_1_all_envs, ...] = [num_envs, 1]
        return torch.cat(rewards, dim=0)


