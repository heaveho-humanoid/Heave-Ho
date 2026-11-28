from active_adaptation.envs.mdp.base import Reward

import torch
from isaaclab.utils.math import quat_apply_inverse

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


class feet_slip(Reward):
    def __init__(
        self, env, body_names: str, weight: float, tolerance: float = 0.0, enabled: bool = True
    ):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        num_agents = self.env.num_agents
        self.contact_sensor_list = [
            self.env.scene[f"contact_forces_{i}"] for i in range(num_agents)
        ]

        self.articulation_body_ids = self.asset.find_bodies(body_names)[0]
        self.body_ids, self.body_names = self.contact_sensor_list[0].find_bodies(body_names)
        self.body_ids = torch.tensor(self.body_ids, device=self.env.device)

        self.tolerance = tolerance

    def compute(self) -> torch.Tensor:
        outputs = []
        for asset, contact_sensor in zip(self.assets, self.contact_sensor_list):
            in_contact = (
                contact_sensor.data.current_contact_time[:, self.body_ids] > 0.02
            )
            feet_vel = asset.data.body_lin_vel_w[:, self.articulation_body_ids, :2]
            feet_vel = (feet_vel.norm(dim=-1) - self.tolerance).clamp(min=0.0, max=1.0)
            slip = (in_contact * feet_vel).sum(dim=1, keepdim=True)
            outputs.append(-slip)
        return _concat_b1(outputs)


class impact_force_l2(Reward):
    def __init__(self, env, body_names, weight: float, enabled: bool = True):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        self.default_mass_total = (
            self.asset.root_physx_view.get_masses()[0].sum() * 9.81
        )
        num_agents = self.env.num_agents
        self.contact_sensor_list = [
            self.env.scene[f"contact_forces_{i}"] for i in range(num_agents)
        ]
        self.body_ids, self.body_names = self.contact_sensor_list[0].find_bodies(body_names)

        print(f"Penalizing impact forces on {self.body_names}.")

    def compute(self) -> torch.Tensor:
        outputs = []
        for contact_sensor in self.contact_sensor_list:
            first_contact = contact_sensor.compute_first_contact(self.env.step_dt)[
                :, self.body_ids
            ]
            contact_forces = contact_sensor.data.net_forces_w_history.norm(
                dim=-1
            ).mean(1)
            force = contact_forces[:, self.body_ids] / self.default_mass_total
            outputs.append(-(force.square() * first_contact).clamp_max(10.0).sum(1, True))
        return _concat_b1(outputs)


class feet_air_time(Reward):
    def __init__(
        self,
        env,
        body_names: str,
        thres: float,
        weight: float,
        enabled: bool = True,
        soft_discount: float = 1.0,
        condition_on_linvel: bool = True,
    ):
        super().__init__(env, weight, enabled)
        self.thres = thres
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        num_agents = self.env.num_agents
        num_physical_envs = self.env.num_physical_envs
        self.contact_sensor_list = [
            self.env.scene[f"contact_forces_{i}"] for i in range(num_agents)
        ]
        self.condition_on_linvel = condition_on_linvel
        self.soft_discount = soft_discount

        self.articulation_body_ids = self.asset.find_bodies(body_names)[0]
        self.body_ids, self.body_names = self.contact_sensor_list[0].find_bodies(body_names)
        self.body_ids = torch.tensor(self.body_ids, device=self.env.device)
        self.reward_list = [
            torch.zeros(num_physical_envs, 1, device=self.env.device)
            for _ in range(num_agents)
        ]

        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        import isaaclab.sim as sim_utils
        self.vis_marker = VisualizationMarkers(
            VisualizationMarkersCfg(
                prim_path="/Visuals/Feet_contact",
                markers={"feet": sim_utils.SphereCfg(
                    radius=0.06,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.5, 0.0)))}
            )
        )
        # Shape: [num_agents, num_physical_envs, num_feet, 3] for multi-agent visualization
        self.vis_marker_pos_w = torch.zeros(
            num_agents, num_physical_envs, len(self.body_ids), 3, device=self.env.device
        )

    def compute(self):
        outputs = []
        for agent_idx, (contact_sensor, reward) in enumerate(zip(self.contact_sensor_list, self.reward_list)):
            first_contact = contact_sensor.compute_first_contact(self.env.step_dt)[
                :, self.body_ids
            ]
            last_air_time = contact_sensor.data.last_air_time[:, self.body_ids]
            reward[:] = torch.sum(
                (last_air_time - self.thres).clamp_max(0.0) * first_contact, dim=1, keepdim=True
            )
            reward *= ~self.env.command_manager.is_standing_env
            violation = ((last_air_time < self.thres) & first_contact).any(dim=1)
            # Apply discount using B1 index
            num_physical_envs = self.env.num_physical_envs
            b1_violation_idx = violation.nonzero(as_tuple=True)[0] + agent_idx * num_physical_envs
            self.env.discount[b1_violation_idx] = self.soft_discount
            outputs.append(reward)
        return _concat_b1(outputs)

    def debug_draw(self):
        self.vis_marker_pos_w.fill_(-100)
        # Visualize all agents
        for agent_idx in range(len(self.assets)):
            asset = self.assets[agent_idx]
            contact_sensor = self.contact_sensor_list[agent_idx]

            feet_pos_w = asset.data.body_pos_w[:, self.articulation_body_ids]
            first_contact = contact_sensor.compute_first_contact(self.env.step_dt)[
                :, self.body_ids
            ]
            self.vis_marker_pos_w[agent_idx, first_contact] = feet_pos_w[first_contact]

        self.vis_marker.visualize(
            translations=self.vis_marker_pos_w.view(-1, 3),
        )


class max_feet_height(Reward):
    def __init__(
        self,
        env,
        body_names: str,
        target_height: float,
        weight: float,
        enabled: bool = True,
    ):
        super().__init__(env, weight, enabled)
        self.target_height = target_height

        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        num_agents = self.env.num_agents
        num_physical_envs = self.env.num_physical_envs
        self.contact_sensor_list = [
            self.env.scene[f"contact_forces_{i}"] for i in range(num_agents)
        ]
        self.body_ids, self.body_names = self.contact_sensor_list[0].find_bodies(body_names)
        self.body_ids = torch.tensor(self.body_ids, device=self.device)

        self.asset_body_ids, self.asset_body_names = self.asset.find_bodies(body_names)

        # Per-agent buffers
        self.in_contact_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), dtype=bool, device=self.device)
            for _ in range(num_agents)
        ]
        self.impact_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), dtype=bool, device=self.device)
            for _ in range(num_agents)
        ]
        self.detach_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), dtype=bool, device=self.device)
            for _ in range(num_agents)
        ]
        self.has_impact_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), dtype=bool, device=self.device)
            for _ in range(num_agents)
        ]
        self.max_height_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), device=self.device)
            for _ in range(num_agents)
        ]
        self.impact_point_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), 3, device=self.device)
            for _ in range(num_agents)
        ]
        self.detach_point_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), 3, device=self.device)
            for _ in range(num_agents)
        ]

    def reset(self, env_ids):
        for has_impact in self.has_impact_list:
            has_impact[env_ids] = False

    def update(self):
        for agent_idx, (asset, contact_sensor) in enumerate(zip(self.assets, self.contact_sensor_list)):
            contact_force = contact_sensor.data.net_forces_w_history[
                :, :, self.body_ids
            ]
            feet_pos_w = asset.data.body_pos_w[:, self.asset_body_ids]
            in_contact = (contact_force.norm(dim=-1) > 0.01).any(dim=1)
            self.impact_list[agent_idx][:] = (~self.in_contact_list[agent_idx]) & in_contact
            self.detach_list[agent_idx][:] = self.in_contact_list[agent_idx] & (~in_contact)
            self.in_contact_list[agent_idx][:] = in_contact
            self.has_impact_list[agent_idx].logical_or_(self.impact_list[agent_idx])
            self.impact_point_list[agent_idx][self.impact_list[agent_idx]] = feet_pos_w[self.impact_list[agent_idx]]
            self.detach_point_list[agent_idx][self.detach_list[agent_idx]] = feet_pos_w[self.detach_list[agent_idx]]
            self.max_height_list[agent_idx][:] = torch.where(
                self.detach_list[agent_idx],
                feet_pos_w[:, :, 2],
                torch.maximum(self.max_height_list[agent_idx], feet_pos_w[:, :, 2]),
            )

    def compute(self) -> torch.Tensor:
        outputs = []
        is_standing = self.env.command_manager.is_standing_env.squeeze(1)
        for agent_idx in range(len(self.assets)):
            reference_height = torch.maximum(
                self.impact_point_list[agent_idx][:, :, 2],
                self.detach_point_list[agent_idx][:, :, 2]
            )
            max_height = self.max_height_list[agent_idx] - reference_height
            penalty = self.impact_list[agent_idx] * (1 - max_height / self.target_height).clamp_min(0.0)
            r = -penalty.sum(dim=1, keepdim=True)
            r[is_standing] = 0
            outputs.append(r)
        return _concat_b1(outputs)

    def debug_draw(self):
        # Only visualize for agent 0
        feet_pos_w = self.asset.data.body_pos_w[:, self.asset_body_ids]
        self.env.debug_draw.point(
            feet_pos_w[self.impact_list[0]],
            color=(1.0, 0.0, 0.0, 1.0),
            size=30,
        )

class feet_contact_count(Reward):
    def __init__(
        self, env, body_names: str, weight: float, enabled: bool = True
    ):
        super().__init__(env, weight, enabled)
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset = self.assets[0]  # reference
        num_agents = self.env.num_agents
        num_physical_envs = self.env.num_physical_envs
        self.contact_sensor_list = [
            self.env.scene[f"contact_forces_{i}"] for i in range(num_agents)
        ]

        self.articulation_body_ids = self.asset.find_bodies(body_names)[0]
        self.body_ids, self.body_names = self.contact_sensor_list[0].find_bodies(body_names)
        self.body_ids = torch.tensor(self.body_ids, device=self.env.device)
        self.first_contact_list = [
            torch.zeros(num_physical_envs, len(self.body_ids), device=self.env.device)
            for _ in range(num_agents)
        ]

    def compute(self):
        outputs = []
        for contact_sensor, first_contact in zip(self.contact_sensor_list, self.first_contact_list):
            first_contact[:] = contact_sensor.compute_first_contact(
                self.env.step_dt
            )[:, self.body_ids]
            outputs.append(first_contact.sum(1, keepdim=True))
        return _concat_b1(outputs)
