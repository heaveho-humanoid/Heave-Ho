from active_adaptation.envs.mdp.base import Observation

import torch
import active_adaptation.utils.symmetry as sym_utils
from active_adaptation.utils.math import EMA
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from active_adaptation.utils.math import batchify
quat_apply_inverse = batchify(quat_apply_inverse)

from typing import TYPE_CHECKING, List
if TYPE_CHECKING:
    from isaaclab.assets.articulation import Articulation
    from isaaclab.sensors import Imu


def _get_robot_assets(env) -> "List[Articulation]":
    """Get all robot assets from environment (multi-agent support)."""
    return env.robots


def _concat_b1(tensors: "List[torch.Tensor]") -> torch.Tensor:
    """Concatenate per-agent tensors into B1 format: [agent_0_all_envs, agent_1_all_envs, ...]"""
    return torch.cat(tensors, dim=0)


class body_pos_b(Observation):
    def __init__(self, env, body_names: str):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.body_indices, self.body_names = self.asset.find_bodies(body_names)
        # Per-agent data
        self.root_quat_w_list = []
        self.root_pos_w_list = []
        self.body_pos_w_list = []
        self.update()

    def update(self):
        self.root_quat_w_list = []
        self.root_pos_w_list = []
        self.body_pos_w_list = []
        for asset in self.assets:
            root_quat_w = yaw_quat(asset.data.root_quat_w).unsqueeze(1)
            root_pos_w = asset.data.root_pos_w.unsqueeze(1).clone()
            # TODO: now assume ground height is 0
            root_pos_w[..., 2] = 0.0
            body_pos_w = asset.data.body_pos_w[:, self.body_indices]
            self.root_quat_w_list.append(root_quat_w)
            self.root_pos_w_list.append(root_pos_w)
            self.body_pos_w_list.append(body_pos_w)

    def compute(self):
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for root_quat_w, root_pos_w, body_pos_w in zip(self.root_quat_w_list, self.root_pos_w_list, self.body_pos_w_list):
            body_pos_b = quat_apply_inverse(root_quat_w, body_pos_w - root_pos_w)
            outputs.append(body_pos_b.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)
    
    def symmetry_transforms(self):
        return sym_utils.cartesian_space_symmetry(self.asset, self.body_names)
    


class body_vel_b(Observation):
    def __init__(self, env, body_names: str, yaw_only: bool=False):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.yaw_only = yaw_only
        self.body_indices, self.body_names = self.asset.find_bodies(body_names)
        self.root_quat_w_list = []
        self.body_vel_w_list = []
        self.update()

    def update(self):
        self.root_quat_w_list = []
        self.body_vel_w_list = []
        for asset in self.assets:
            if self.yaw_only:
                root_quat_w = yaw_quat(asset.data.root_quat_w).unsqueeze(1)
            else:
                root_quat_w = asset.data.root_quat_w.unsqueeze(1)
            body_vel_w = asset.data.body_vel_w[:, self.body_indices]
            self.root_quat_w_list.append(root_quat_w)
            self.body_vel_w_list.append(body_vel_w)

    def compute(self):
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for root_quat_w, body_vel_w in zip(self.root_quat_w_list, self.body_vel_w_list):
            body_lin_vel_b = quat_apply_inverse(root_quat_w, body_vel_w[:, :, :3])
            outputs.append(body_lin_vel_b.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        return sym_utils.cartesian_space_symmetry(self.asset, self.body_names)


    


   

class root_linvel_b(Observation):
    def __init__(self, env, gammas=(0.,), yaw_only: bool=False):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.yaw_only = yaw_only
        self.ema_list = [EMA(asset.data.root_lin_vel_w, gammas=gammas) for asset in self.assets]
        for asset, ema in zip(self.assets, self.ema_list):
            ema.update(asset.data.root_lin_vel_w)
        self.quat_list = []
        self.update()

    def reset(self, env_ids: torch.Tensor):
        for ema in self.ema_list:
            ema.reset(env_ids)

    def post_step(self, substep):
        for asset, ema in zip(self.assets, self.ema_list):
            ema.update(asset.data.root_lin_vel_w)

    def update(self):
        self.quat_list = []
        for asset in self.assets:
            if self.yaw_only:
                quat = yaw_quat(asset.data.root_quat_w).unsqueeze(1)
            else:
                quat = asset.data.root_quat_w.unsqueeze(1)
            self.quat_list.append(quat)

    def compute(self) -> torch.Tensor:
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for quat, ema in zip(self.quat_list, self.ema_list):
            linvel = ema.ema
            linvel = quat_apply_inverse(quat, linvel)
            outputs.append(linvel.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        transform = sym_utils.SymmetryTransform(perm=torch.arange(3), signs=[1, -1, 1])
        return transform

class body_height(Observation):
    # this will use ray casting to compute the height of the ground under the body
    def __init__(self, env, body_names: str):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.body_ids, self.body_names = self.asset.find_bodies(body_names)
        self.body_ids = torch.as_tensor(self.body_ids, device=self.device)

    def compute(self):
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for asset in self.assets:
            body_pos_w = asset.data.body_pos_w[:, self.body_ids]
            body_height = body_pos_w[:, :, 2] - self.env.get_ground_height_at(body_pos_w)
            outputs.append(body_height.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        return sym_utils.cartesian_space_symmetry(self.asset, self.body_names, sign=(1,))
