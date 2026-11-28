import torch
import numpy as np
import logging
from typing import Union, TYPE_CHECKING, Dict, Tuple, List

import active_adaptation
from active_adaptation.utils.math import quat_rotate, quat_rotate_inverse

import isaaclab.utils.string as string_utils


if TYPE_CHECKING:
    from isaaclab.assets import Articulation


from isaaclab.actuators import DCMotor, ImplicitActuator

from active_adaptation.envs.mdp.base import Randomization


def _get_robot_assets(env) -> "List[Articulation]":
    """Get all robot assets from environment (multi-agent support)."""
    return env.robots

RangeType = Tuple[float, float]
NestedRangeType = Union[RangeType, Dict[str, RangeType]]


class motor_params_implicit(Randomization):
    def __init__(self, env, stiffness_range=None, damping_range=None, armature_range=None, friction_range=None):
        super().__init__(env)
        # Multi-agent support: store all robot assets
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        # Use first robot as reference for configuration
        self.asset = self.assets[0]

        self.stiffness_range = dict(stiffness_range) if stiffness_range is not None else None
        self.damping_range = dict(damping_range) if damping_range is not None else None
        self.armature_range = dict(armature_range) if armature_range is not None else None
        self.friction_range = dict(friction_range) if friction_range is not None else None

        if self.stiffness_range is not None:
            ids, _, value = string_utils.resolve_matching_names_values(self.stiffness_range, self.asset.joint_names)
            self.stiffness_id = torch.tensor(ids, device=self.device)
            self.stiffness_default = self.asset.data.joint_stiffness[0, self.stiffness_id]
            low, high = (torch.tensor(value, device=self.device) * self.stiffness_default.unsqueeze(1)).unbind(1)
            self.stiffness_low = low
            self.stiffness_scale = high - low

        if self.damping_range is not None:
            ids, _, value = string_utils.resolve_matching_names_values(self.damping_range, self.asset.joint_names)
            self.damping_id = torch.tensor(ids, device=self.device)
            self.damping_default = self.asset.data.joint_damping[0, self.damping_id]
            low, high = (torch.tensor(value, device=self.device) * self.damping_default.unsqueeze(1)).unbind(1)
            self.damping_low = low
            self.damping_scale = high - low

        if self.armature_range is not None:
            ids, _, value = string_utils.resolve_matching_names_values(self.armature_range, self.asset.joint_names)
            self.armature_id = torch.tensor(ids, device=self.device)
            low, high = torch.tensor(value, device=self.device).unbind(1)
            self.armature_low = low
            self.armature_scale = high - low

        if self.friction_range is not None:
            ids, _, value = string_utils.resolve_matching_names_values(self.friction_range, self.asset.joint_names)
            self.friction_id = torch.tensor(ids, device=self.device)
            low, high = torch.tensor(value, device=self.device).unbind(1)
            self.friction_low = low
            self.friction_scale = high - low

    def reset(self, env_ids):
        # Generate randomized values once, apply to all robots
        if self.stiffness_range is not None:
            stiffness = torch.rand(len(env_ids), len(self.stiffness_id), device=self.device) * self.stiffness_scale + self.stiffness_low
        if self.damping_range is not None:
            damping = torch.rand(len(env_ids), len(self.damping_id), device=self.device) * self.damping_scale + self.damping_low
        if self.armature_range is not None:
            armature = torch.rand(len(env_ids), len(self.armature_id), device=self.device) * self.armature_scale + self.armature_low
        if self.friction_range is not None:
            friction = torch.rand(len(env_ids), len(self.friction_id), device=self.device) * self.friction_scale + self.friction_low

        # Apply to all robots
        for asset in self.assets:
            if self.stiffness_range is not None:
                asset.write_joint_stiffness_to_sim(stiffness, self.stiffness_id, env_ids)
            if self.damping_range is not None:
                asset.write_joint_damping_to_sim(damping, self.damping_id, env_ids)
            if self.armature_range is not None:
                asset.write_joint_armature_to_sim(armature, self.armature_id, env_ids)
            if self.friction_range is not None:
                asset.write_joint_friction_coefficient_to_sim(friction, self.friction_id, env_ids)


class perturb_body_materials(Randomization):
    def __init__(
        self,
        env,
        body_names,
        static_friction_range = (0.6, 1.0),
        dynamic_friction_range = (0.6, 1.0),
        restitution_range=(0.0, 0.2),
        homogeneous: bool=False,
        static_dynamic_friction_ratio_range=None,
    ):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]

        self.body_ids, self.body_names = self.asset.find_bodies(body_names)

        self.static_friction_range = static_friction_range
        self.dynamic_friction_range = dynamic_friction_range
        self.restitution_range = restitution_range
        self.homogeneous = homogeneous
        if static_dynamic_friction_ratio_range is not None:
            if not 1.0 <= static_dynamic_friction_ratio_range[0] <= static_dynamic_friction_ratio_range[1]:
                raise ValueError("Static/dynamic friction ratio must be ordered and >= 1")
        self.static_dynamic_friction_ratio_range = static_dynamic_friction_ratio_range

        self.default_materials = (
            self.asset.root_physx_view.get_material_properties()
        )

        num_shapes_per_body = []
        for link_path in self.asset.root_physx_view.link_paths[0]:
            link_physx_view = self.asset._physics_sim_view.create_rigid_body_view(link_path)  # type: ignore
            num_shapes_per_body.append(link_physx_view.max_shapes)
        cumsum = np.cumsum([0,] + num_shapes_per_body)
        self.shape_ids = torch.cat([
            torch.arange(cumsum[i], cumsum[i+1])
            for i in self.body_ids
        ])
        self.num_buckets = 64
        self.static_friction_buckets = sample_uniform((self.num_buckets,), *self.static_friction_range)
        self.dynamic_friction_buckets = sample_uniform((self.num_buckets,), *self.dynamic_friction_range)
        if self.static_dynamic_friction_ratio_range is not None:
            self.static_friction_buckets = self.dynamic_friction_buckets * sample_uniform(
                (self.num_buckets,), *self.static_dynamic_friction_ratio_range
            )
        self.restitution_buckets = sample_uniform((self.num_buckets,), *self.restitution_range)

    def startup(self):
        logging.info(f"Randomize body materials of {self.body_names} upon startup.")

        # Generate randomized values once
        # Use num_physical_envs since material properties are per-physical-env
        num_physical_envs = self.env.num_physical_envs
        if self.homogeneous:
            shape = (num_physical_envs, 1)
        else:
            shape = (num_physical_envs, len(self.shape_ids))
        static_friction = self.static_friction_buckets[torch.randint(0, self.num_buckets, shape)]
        dynamic_friction = self.dynamic_friction_buckets[torch.randint(0, self.num_buckets, shape)]
        if self.static_dynamic_friction_ratio_range is not None:
            # Select the paired bucket so static >= dynamic for every shape.
            bucket_ids = torch.randint(0, self.num_buckets, shape)
            static_friction = self.static_friction_buckets[bucket_ids]
            dynamic_friction = self.dynamic_friction_buckets[bucket_ids]
        restitution = self.restitution_buckets[torch.randint(0, self.num_buckets, shape)]

        # Apply to all robots
        for asset in self.assets:
            default_materials = asset.root_physx_view.get_material_properties()
            materials = default_materials.clone()
            materials[:, self.shape_ids, 0] = static_friction
            materials[:, self.shape_ids, 1] = dynamic_friction
            materials[:, self.shape_ids, 2] = restitution

            indices = torch.arange(asset.num_instances)
            asset.root_physx_view.set_material_properties(materials.flatten(), indices)
            asset.data.body_materials = materials.to(self.device)


class feet_ground_materials(perturb_body_materials):
    """Separate registry entry for foot-ground DR, independent of hand materials."""


class perturb_body_mass(Randomization):
    def __init__(
        self, env, **perturb_ranges: Tuple[float, float]
    ):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]

        self.body_ids, self.body_names, values = string_utils.resolve_matching_names_values(
            perturb_ranges, self.asset.body_names
        )
        self.mass_ranges = torch.tensor(values)
        print(self.body_names)

    def startup(self):
        logging.info(f"Randomize body masses of {self.body_names} upon startup.")

        # Generate scale once (use first robot's data as reference)
        masses_ref = self.asset.data.default_mass.clone()
        scale = uniform(
            self.mass_ranges[:, 0].expand_as(masses_ref[:, self.body_ids]),
            self.mass_ranges[:, 1].expand_as(masses_ref[:, self.body_ids])
        )
        print(f"Default masses: {masses_ref[0]}")

        # Apply to all robots
        for asset in self.assets:
            masses = asset.data.default_mass.clone()
            inertias = asset.data.default_inertia.clone()
            masses[:, self.body_ids] *= scale
            inertias[:, self.body_ids] *= scale.unsqueeze(-1)
            indices = torch.arange(asset.num_instances)
            asset.root_physx_view.set_masses(masses, indices)
            asset.root_physx_view.set_inertias(inertias, indices)
            assert torch.allclose(asset.root_physx_view.get_masses(), masses)

class perturb_body_com(Randomization):
    def __init__(self, env, body_names, com_range=(-0.05, 0.05)):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]

        self.com_range = com_range
        self.body_ids, self.body_names = self.asset.find_bodies(body_names)

    def startup(self):
        # Generate random offset once
        rand_offset = sample_uniform((self.asset.num_instances, len(self.body_ids), 3), *self.com_range)

        # Apply to all robots
        for asset in self.assets:
            ALL_INDICES = torch.arange(asset.num_instances)
            coms = asset.root_physx_view.get_coms()
            coms[:, self.body_ids, :3] += rand_offset
            asset.root_physx_view.set_coms(coms, indices=ALL_INDICES)


class random_joint_offset(Randomization):
    def __init__(self, env, **offset_range: Tuple[float, float]):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]

        self.joint_ids, _, self.offset_range = string_utils.resolve_matching_names_values(dict(offset_range), self.asset.joint_names)

        # Use num_physical_envs
        num_physical_envs = self.env.num_physical_envs
        self.joint_ids = torch.tensor(self.joint_ids, device=self.device)
        self.offset_range = torch.tensor(self.offset_range, device=self.device).unsqueeze(0).expand(num_physical_envs, -1, -1)

        self.action_manager = self.env.action_manager

    def reset(self, env_ids: torch.Tensor):
        offset = uniform(self.offset_range[env_ids, :, 0], self.offset_range[env_ids, :, 1])
        # Apply same offset to all agents' actions using offset_list
        for agent_idx in range(len(self.assets)):
            self.action_manager.offset_list[agent_idx][env_ids.unsqueeze(1), self.joint_ids] = offset




        

def clamp_norm(x: torch.Tensor, min: float = 0.0, max: float = torch.inf):
    x_norm = x.norm(dim=-1, keepdim=True).clamp(1e-6)
    x = torch.where(x_norm < min, x / x_norm * min, x)
    x = torch.where(x_norm > max, x / x_norm * max, x)
    return x


def random_scale(x: torch.Tensor, low: float, high: float, homogeneous: bool=False):
    if homogeneous:
        u = torch.rand(*x.shape[:1], 1, device=x.device)
    else:
        u = torch.rand_like(x)
    return x * (u * (high - low) + low), u

def random_shift(x: torch.Tensor, low: float, high: float):
    return x + x * (torch.rand_like(x) * (high - low) + low)

def sample_uniform(size, low: float, high: float, device: torch.device = "cpu"):
    return torch.rand(size, device=device) * (high - low) + low

def uniform(low: torch.Tensor, high: torch.Tensor):
    r = torch.rand_like(low)
    return low + r * (high - low)

def uniform_like(x: torch.Tensor, low: torch.Tensor, high: torch.Tensor):
    r = torch.rand_like(x)
    return low + r * (high - low)

def log_uniform(low: torch.Tensor, high: torch.Tensor):
    return uniform(low.log(), high.log()).exp()

def angle_mix(a: torch.Tensor, b: torch.Tensor, weight: float=0.1):
    d = a - b
    d[d > torch.pi] -= 2 * torch.pi
    d[d < -torch.pi] += 2 * torch.pi
    return a - d * weight
