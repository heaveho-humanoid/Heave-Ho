from active_adaptation.envs.mdp.base import Reward

import torch
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.utils.string import resolve_matching_names

from typing import TYPE_CHECKING, List
if TYPE_CHECKING:
    from isaaclab.assets.articulation import Articulation
    from isaaclab.sensors import ContactSensor


def _get_robot_assets(env) -> "List[Articulation]":
    """Get all robot assets from environment (multi-agent support)."""
    return env.robots


def _concat_b1(tensors: "List[torch.Tensor]") -> torch.Tensor:
    """Concatenate per-agent tensors into B1 format: [agent_0_all_envs, agent_1_all_envs, ...]"""
    return torch.cat(tensors, dim=0)


class survival(Reward):
    def compute(self):
        return torch.ones(self.num_envs, 1, device=self.device)


class joint_pos_limits(Reward):
    def __init__(self, env, weight: float, joint_names: str | List[str] =".*", soft_factor: float=0.9, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        self.joint_ids, self.joint_names = resolve_matching_names(joint_names, self.asset.joint_names)
        jpos_limits = self.asset.data.joint_pos_limits[:, self.joint_ids]
        jpos_mean = (jpos_limits[..., 0] + jpos_limits[..., 1]) / 2
        jpos_range = jpos_limits[..., 1] - jpos_limits[..., 0]
        self.soft_limits = torch.zeros_like(jpos_limits)
        self.soft_limits[..., 0] = jpos_mean - 0.5 * jpos_range * soft_factor
        self.soft_limits[..., 1] = jpos_mean + 0.5 * jpos_range * soft_factor

    def compute(self) -> torch.Tensor:
        outputs = []
        for asset in self.assets:
            jpos = asset.data.joint_pos[:, self.joint_ids]
            violation_min = (self.soft_limits[..., 0] - jpos).clamp_min(0.0)
            violation_max = (jpos - self.soft_limits[..., 1]).clamp_min(0.0)
            outputs.append(-(violation_min + violation_max).sum(1, keepdim=True))
        return _concat_b1(outputs)

class joint_torque_limits(Reward):
    def __init__(self, env, weight: float, joint_names: str | List[str] =".*", soft_factor: float=0.9, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        self.joint_ids, self.joint_names = resolve_matching_names(joint_names, self.asset.joint_names)
        self.soft_limits = self.asset.data.joint_effort_limits[:, self.joint_ids] * soft_factor

    def compute(self) -> torch.Tensor:
        outputs = []
        for asset in self.assets:
            applied_torque = asset.data.applied_torque[:, self.joint_ids]
            violation_high = (applied_torque / self.soft_limits - 1.0).clamp_min(0.0)
            violation_low = (-applied_torque / self.soft_limits - 1.0).clamp_min(0.0)
            outputs.append(-(violation_high + violation_low).sum(dim=1, keepdim=True))
        return _concat_b1(outputs)

class action_rate_l2(Reward):
    """Penalize the rate of change of the action"""
    def __init__(self, env, weight: float, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.action_manager = self.env.action_manager

    def compute(self) -> torch.Tensor:
        # action_buf_list is already in B1 format after concatenation
        outputs = []
        for action_buf in self.action_manager.action_buf_list:
            action_diff = action_buf[:, :, 0] - action_buf[:, :, 1]
            rew = -action_diff.square().sum(dim=-1, keepdim=True)
            outputs.append(rew)
        return _concat_b1(outputs)


class joint_vel_l2(Reward):
    def __init__(self, env, joint_names: str, weight: float, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        self.joint_ids, _ = self.asset.find_joints(joint_names)
        num_physical_envs = self.env.num_physical_envs
        self.joint_vel_list = [
            torch.zeros(num_physical_envs, 2, len(self.joint_ids), device=self.device)
            for _ in self.assets
        ]

    def post_step(self, substep):
        for asset, joint_vel in zip(self.assets, self.joint_vel_list):
            joint_vel[:, substep % 2] = asset.data.joint_vel[:, self.joint_ids]

    def compute(self) -> torch.Tensor:
        outputs = []
        for joint_vel in self.joint_vel_list:
            jv = joint_vel.mean(1)
            outputs.append(-jv.square().clamp_max(5.0).sum(1, True))
        return _concat_b1(outputs)


    