from active_adaptation.envs.mdp.base import Command
from active_adaptation.utils.motion import MotionDataset, MotionData

from typing import List, Dict, Tuple, TYPE_CHECKING
from omegaconf import DictConfig
if TYPE_CHECKING:
    from isaaclab.sensors import ContactSensor
    from isaaclab.assets import Articulation, RigidObject

import torch
import numpy as np
from isaaclab.utils.math import sample_uniform, quat_from_euler_xyz, quat_mul, quat_apply, quat_apply_inverse
from tensordict import TensorDict
from active_adaptation.utils.math import batchify
quat_apply = batchify(quat_apply)
quat_apply_inverse = batchify(quat_apply_inverse)
torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)

class RobotTracking(Command):
    def __init__(
        self, env, data_path: List[str] | str,
        tracking_keypoint_names: List[str],
        tracking_joint_names: List[str],
        # reset parameters
        root_body_name: str = "pelvis",
        reset_range: Tuple[float, float] | None = None,
        # Per-reset probability of forcing start_t=0 (noRSI) when reset_range is None.
        # 0.0 (default) = pure RSI (current behavior). 1.0 = pure noRSI from frame 0.
        # 0.5 = each env at each reset has 50% chance of frame 0, 50% of random RSI.
        # Useful for combining RSI's robustness with noRSI's clean canonical trajectory.
        mix_norsi_ratio: float = 0.0,
        pose_range: Dict[str, Tuple[float, float]] = {
            "x": (-0.0, 0.0),
            "y": (-0.0, 0.0),
            "z": (-0.0, 0.0),
            "roll": (-0., 0.),
            "pitch": (-0., 0.),
            "yaw": (-0., 0.)},
        velocity_range: Dict[str, Tuple[float, float]] = {
            "x": (-0., 0.),
            "y": (-0., 0.),
            "z": (-0., 0.),
            "roll": (-0., 0.),
            "pitch": (-0., 0.),
            "yaw": (-0., 0.)},
        init_joint_pos_noise: float = 0.0,
        init_joint_vel_noise: float = 0.0,
        # observation parameters
        future_steps: List[int] = [1, 2, 8, 16],
        call_update: bool = True,
        sample_motion: bool = False,
        replay_motion: bool = False,
    ):
        from . import observations
        from . import rewards
        from . import randomizations
        from . import terminations
        super().__init__(env)

        # Multi-agent support
        self.num_agents = self.env.num_agents
        self.assets: List[Articulation] = self.env.robots

        # Load datasets for each agent (returns List[MotionDataset])
        self.datasets: List[MotionDataset] = MotionDataset.create_from_path(
            data_path,
            isaac_joint_names=self.assets[0].joint_names,
            target_fps=int(1/self.env.step_dt)
        )
        self.datasets = [ds.to(self.device) for ds in self.datasets]
        assert len(self.datasets) == self.num_agents, \
            f"Number of datasets ({len(self.datasets)}) must match num_agents ({self.num_agents})"

        # Set tracking body and joint names for observation and termination (same for all agents)
        self.tracking_keypoint_names = self.assets[0].find_bodies(tracking_keypoint_names)[1]
        self.tracking_body_indices_motion = [self.datasets[0].body_names.index(name) for name in self.tracking_keypoint_names]
        self.tracking_body_indices_asset = [self.assets[0].body_names.index(name) for name in self.tracking_keypoint_names]

        self.tracking_joint_names = self.assets[0].find_joints(tracking_joint_names)[1]
        self.tracking_joint_indices_motion = [self.datasets[0].joint_names.index(name) for name in self.tracking_joint_names]
        self.tracking_joint_indices_asset = [self.assets[0].joint_names.index(name) for name in self.tracking_joint_names]

        self.num_tracking_bodies = len(self.tracking_body_indices_asset)
        self.num_tracking_joints = len(self.tracking_joint_indices_asset)
        self.num_future_steps = len(future_steps)

        # get root body and joint indices in motion for reset
        self.root_body_name = root_body_name
        self.root_body_idx_motion = self.datasets[0].body_names.index(root_body_name)

        asset_joint_names = self.assets[0].joint_names
        self.asset_joint_idx_motion = [self.datasets[0].joint_names.index(joint_name) for joint_name in asset_joint_names]

        # Time-sync variables use num_physical_envs (not num_envs = num_physical_envs * num_agents)
        # because all agents share the same time within each physical environment
        num_physical_envs = self.num_physical_envs
        with torch.device(self.device):
            self.is_standing_env = torch.zeros(num_physical_envs, 1, dtype=bool)
            self.future_steps = torch.tensor(future_steps)

            # Shared across all agents within each physical env (time sync)
            self.motion_ids = torch.zeros(num_physical_envs, dtype=torch.long)
            self.motion_len = torch.zeros(num_physical_envs, dtype=torch.long)
            self.motion_starts = torch.zeros(num_physical_envs, dtype=torch.long)
            self.motion_ends = torch.zeros(num_physical_envs, dtype=torch.long)
            self.t = torch.zeros(num_physical_envs, dtype=torch.long)
            self.replay_motion_t = torch.zeros(num_physical_envs, dtype=torch.long)

            self.eval_t = torch.randint(0, self.datasets[0].lengths[0], (num_physical_envs,), device=self.device)

        self.reset_range = reset_range
        self.mix_norsi_ratio = float(mix_norsi_ratio)
        # Optional per-env RSI window [lo, hi] (frames of the concatenated motion), set by subclasses (skill_boxes).
        # Starts are drawn from [lo, hi - rsi_guard] so an episode never runs into the next segment.
        self.rsi_window: torch.Tensor | None = None
        self.rsi_guard = 0

        pose_range_list = [pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        self.pose_range = torch.tensor(pose_range_list, device=self.device)
        velocity_range_list = [velocity_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        self.velocity_range = torch.tensor(velocity_range_list, device=self.device)

        self.init_joint_pos_noise = init_joint_pos_noise
        self.init_joint_vel_noise = init_joint_vel_noise

        self.first_sample_motion = True
        self.sample_motion = sample_motion
        self.replay_motion = replay_motion

        if self.replay_motion:
            self.pose_range.fill_(0.0)
            self.init_joint_pos_noise = 0.0
            self.init_joint_vel_noise = 0.0

        if call_update:
            self._init_debug_draw()
            self.update()
        
    def _sample_motions(self, env_ids: torch.Tensor) -> None:
        # All agents share the same motion_ids and t (time sync)
        if self.sample_motion or self.first_sample_motion:
            # sample motion id and start time for each env (shared by all agents)
            motion_ids = torch.randint(0, self.datasets[0].num_motions, size=(len(env_ids),), device=self.device)
            self.motion_ids[env_ids] = motion_ids
            self.motion_len[env_ids] = motion_len = self.datasets[0].lengths[motion_ids]
            self.motion_starts[env_ids] = self.datasets[0].starts[motion_ids]
            self.motion_ends[env_ids] = self.datasets[0].ends[motion_ids]
            self.first_sample_motion = False
        else:
            motion_len = self.motion_len[env_ids]

        if self.rsi_window is not None:
            lo, hi = self.rsi_window[env_ids].unbind(-1)
            span = (hi - lo - self.rsi_guard).clamp_min(1)
            start_t = lo + (torch.rand(len(env_ids), device=self.device) * span).long()
        elif self.reset_range is None:
            max_len = motion_len - self.future_steps[-1]
            start_phase = torch.rand(len(env_ids), device=self.device)
            start_t = (start_phase * max_len).long()
            # Mix in noRSI (frame 0) for a fraction of envs each reset.
            # Only active when reset_range is None (i.e. RSI mode) and ratio > 0.
            if self.mix_norsi_ratio > 0.0:
                norsi_mask = torch.rand(len(env_ids), device=self.device) < self.mix_norsi_ratio
                start_t = torch.where(norsi_mask, torch.zeros_like(start_t), start_t)
        else:
            start_t = torch.randint(*self.reset_range, (len(env_ids),), device=self.device)

        if not self.env.training:
            start_t.fill_(0)
            if self.rsi_window is not None:
                start_t = self.rsi_window[env_ids, 0].clone()

        if self.replay_motion:
            if self.rsi_window is not None:   # replay each env's own segment, looping inside it
                lo, hi = self.rsi_window[env_ids].unbind(-1)
                self.replay_motion_t[env_ids] = lo + (self.replay_motion_t[env_ids] + 1 - lo) % (hi - lo + 1)
            else:
                self.replay_motion_t[env_ids] = (self.replay_motion_t[env_ids] + 1) % motion_len
            start_t = self.replay_motion_t[env_ids]

        # All agents start at the same time
        self.t[env_ids] = start_t


    def sample_init(self, env_ids: torch.Tensor) -> List[torch.Tensor]:
        """Sample initial states for all agents.

        Returns:
            List[torch.Tensor]: List of init_root_state for each agent, shape [len(env_ids), 13]
        """
        self._sample_motions(env_ids)

        # Get motion reset data for each agent
        self._motion_resets: List[MotionData] = []
        init_root_states: List[torch.Tensor] = []

        for agent_idx in range(self.num_agents):
            dataset = self.datasets[agent_idx]
            asset = self.assets[agent_idx]

            # All agents use the same motion_ids and t (time sync)
            motion_reset: MotionData = dataset.get_slice(self.motion_ids[env_ids], self.t[env_ids], 1).squeeze(1)
            self._motion_resets.append(motion_reset)

            # shape: [len(env_ids), num_bodies/num_joints, 3/4/...]
            init_root_pos = motion_reset.body_pos_w[:, self.root_body_idx_motion]
            init_root_quat = motion_reset.body_quat_w[:, self.root_body_idx_motion]
            init_root_lin_vel = motion_reset.body_lin_vel_w[:, self.root_body_idx_motion]
            init_root_ang_vel = motion_reset.body_ang_vel_w[:, self.root_body_idx_motion]

            # poses
            rand_samples = sample_uniform(self.pose_range[:, 0], self.pose_range[:, 1], (len(env_ids), 6), device=self.device)
            if not self.env.training:
                rand_samples.fill_(0.0)
            positions = init_root_pos + self.env.scene.env_origins[env_ids] + rand_samples[:, 0:3]
            orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
            orientations = quat_mul(init_root_quat, orientations_delta)

            # velocities
            rand_samples = sample_uniform(self.velocity_range[:, 0], self.velocity_range[:, 1], (len(env_ids), 6), device=self.device)
            if not self.env.training:
                rand_samples.fill_(0.0)
            velocities = torch.cat([init_root_lin_vel, init_root_ang_vel], dim=-1) + rand_samples

            # Store init_root_state for locomotion.py to write to sim
            init_root_state = torch.cat([positions, orientations, velocities], dim=-1)
            init_root_states.append(init_root_state)

            # Write joint state to sim
            init_joint_pos = motion_reset.joint_pos[:, self.asset_joint_idx_motion]
            init_joint_vel = motion_reset.joint_vel[:, self.asset_joint_idx_motion]

            joint_pos_noise = sample_uniform(-1, 1, (init_joint_pos.shape[0], init_joint_pos.shape[1]), device=self.device) * self.init_joint_pos_noise
            joint_vel_noise = sample_uniform(-1, 1, (init_joint_vel.shape[0], init_joint_vel.shape[1]), device=self.device) * self.init_joint_vel_noise

            init_joint_pos = init_joint_pos + joint_pos_noise
            init_joint_vel = init_joint_vel + joint_vel_noise

            joint_pos_limits = asset.data.soft_joint_pos_limits[env_ids]
            joint_vel_limits = asset.data.soft_joint_vel_limits[env_ids]
            init_joint_pos = init_joint_pos.clamp(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
            init_joint_vel = init_joint_vel.clamp(-joint_vel_limits, joint_vel_limits)

            asset.write_joint_state_to_sim(init_joint_pos, init_joint_vel, env_ids=env_ids)

        return init_root_states
    
    @property
    def success(self):
        return (self.t >= self.motion_len - 1).unsqueeze(1)
    
    @property
    def finished(self):
        # Returns [num_physical_envs, 1] since truncation is per physical env
        if self.replay_motion:
            return torch.ones(self.num_physical_envs, 1, dtype=bool, device=self.device)
        return (self.t >= self.motion_len).unsqueeze(1)

    def update(self):
        # Store per-agent data in lists
        self.future_ref_motions: List[MotionData] = []
        self.ref_body_pos_future_w_list: List[torch.Tensor] = []
        self.ref_body_lin_vel_future_w_list: List[torch.Tensor] = []
        self.ref_body_quat_future_w_list: List[torch.Tensor] = []
        self.ref_body_ang_vel_future_w_list: List[torch.Tensor] = []
        self.ref_joint_pos_future_list: List[torch.Tensor] = []
        self.ref_joint_vel_future_list: List[torch.Tensor] = []
        self.ref_root_pos_future_w_list: List[torch.Tensor] = []
        self.ref_root_quat_future_w_list: List[torch.Tensor] = []
        self.ref_root_lin_vel_future_w_list: List[torch.Tensor] = []
        self.ref_root_ang_vel_future_w_list: List[torch.Tensor] = []

        self.robot_body_pos_w_list: List[torch.Tensor] = []
        self.robot_body_lin_vel_w_list: List[torch.Tensor] = []
        self.robot_body_quat_w_list: List[torch.Tensor] = []
        self.robot_body_ang_vel_w_list: List[torch.Tensor] = []
        self.robot_joint_pos_list: List[torch.Tensor] = []
        self.robot_joint_vel_list: List[torch.Tensor] = []
        self.robot_root_pos_w_list: List[torch.Tensor] = []
        self.robot_root_quat_w_list: List[torch.Tensor] = []

        for agent_idx in range(self.num_agents):
            dataset = self.datasets[agent_idx]
            asset = self.assets[agent_idx]

            # future ref motion for actor observation (all agents share same t)
            future_ref_motion = dataset.get_slice(self.motion_ids, self.t, steps=self.future_steps)
            self.future_ref_motions.append(future_ref_motion)
            # shape: [num_envs, len(future_steps), num_bodies/num_joints, 3/4/...]

            # Observations: future ref body and joint states
            self.ref_body_pos_future_w_list.append(
                future_ref_motion.body_pos_w[..., self.tracking_body_indices_motion, :] + self.env.scene.env_origins[:, None, None, :]
            )
            self.ref_body_lin_vel_future_w_list.append(future_ref_motion.body_lin_vel_w[..., self.tracking_body_indices_motion, :])
            self.ref_body_quat_future_w_list.append(future_ref_motion.body_quat_w[..., self.tracking_body_indices_motion, :])
            self.ref_body_ang_vel_future_w_list.append(future_ref_motion.body_ang_vel_w[..., self.tracking_body_indices_motion, :])
            self.ref_joint_pos_future_list.append(future_ref_motion.joint_pos[..., self.tracking_joint_indices_motion])
            self.ref_joint_vel_future_list.append(future_ref_motion.joint_vel[..., self.tracking_joint_indices_motion])
            self.ref_root_pos_future_w_list.append(
                future_ref_motion.body_pos_w[..., self.root_body_idx_motion, :] + self.env.scene.env_origins[:, None, :]
            )
            self.ref_root_quat_future_w_list.append(future_ref_motion.body_quat_w[..., self.root_body_idx_motion, :])
            self.ref_root_lin_vel_future_w_list.append(future_ref_motion.body_lin_vel_w[..., self.root_body_idx_motion, :])
            self.ref_root_ang_vel_future_w_list.append(future_ref_motion.body_ang_vel_w[..., self.root_body_idx_motion, :])

            # Reward: current robot body and joint states
            self.robot_body_pos_w_list.append(asset.data.body_link_pos_w[:, self.tracking_body_indices_asset])
            self.robot_body_lin_vel_w_list.append(asset.data.body_com_lin_vel_w[:, self.tracking_body_indices_asset])
            self.robot_body_quat_w_list.append(asset.data.body_link_quat_w[:, self.tracking_body_indices_asset])
            self.robot_body_ang_vel_w_list.append(asset.data.body_com_ang_vel_w[:, self.tracking_body_indices_asset])
            self.robot_joint_pos_list.append(asset.data.joint_pos[:, self.tracking_joint_indices_asset])
            self.robot_joint_vel_list.append(asset.data.joint_vel[:, self.tracking_joint_indices_asset])
            self.robot_root_pos_w_list.append(asset.data.root_link_pos_w)
            self.robot_root_quat_w_list.append(asset.data.root_link_quat_w)

        # Current ref states (first future step) - stored as lists
        self.current_ref_motions: List[MotionData] = [m[:, 0] for m in self.future_ref_motions]
        self.ref_body_pos_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_body_pos_future_w_list]
        self.ref_body_lin_vel_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_body_lin_vel_future_w_list]
        self.ref_body_quat_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_body_quat_future_w_list]
        self.ref_body_ang_vel_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_body_ang_vel_future_w_list]
        self.ref_joint_pos_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_joint_pos_future_list]
        self.ref_joint_vel_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_joint_vel_future_list]
        self.ref_root_pos_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_root_pos_future_w_list]
        self.ref_root_quat_w_list: List[torch.Tensor] = [t[:, 0] for t in self.ref_root_quat_future_w_list]

        # Visualize all agents
        for agent_idx in range(self.num_agents):
            self.all_marker_pos_w[agent_idx * 2] = self.robot_body_pos_w_list[agent_idx]
            self.all_marker_pos_w[agent_idx * 2 + 1] = self.ref_body_pos_w_list[agent_idx]

        # dataset frame of the current reference (ref_*_list), for rewards that precompute per-frame tables
        self.ref_frame_idx = (self.motion_starts + self.t).clamp_max(self.motion_ends - 1)
        self.t += 1
    
    def _init_debug_draw(self):

        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        import isaaclab.sim as sim_utils
        vis_markers_cfg = VisualizationMarkersCfg(
            prim_path="/Visuals/Keypoints",
            markers={
                "robot": sim_utils.SphereCfg(
                    radius=0.04,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.0, 1.0, 0.0)
                    ),
                ),
                "reference": sim_utils.SphereCfg(
                    radius=0.04,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(1.0, 0.0, 0.0)
                    ),
                ),
            },
        )
        self.vis_markers = VisualizationMarkers(vis_markers_cfg)
        # Visualize all agents: each agent has robot (green) and reference (red) markers
        # Shape: [2 * num_agents, num_physical_envs, num_tracking_bodies, 3]
        # Layout: [agent_0_robot, agent_0_ref, agent_1_robot, agent_1_ref, ...]
        num_markers_per_type = self.num_physical_envs * self.num_tracking_bodies
        # marker_indices: 0 = robot (green), 1 = reference (red)
        self.marker_indices = []
        for agent_idx in range(self.num_agents):
            self.marker_indices.extend([0] * num_markers_per_type)  # robot markers
            self.marker_indices.extend([1] * num_markers_per_type)  # reference markers
        self.all_marker_pos_w = torch.zeros(2 * self.num_agents, self.num_physical_envs, self.num_tracking_bodies, 3, device=self.device)

    def debug_draw(self):

        if self.replay_motion:
            self.all_marker_pos_w.fill_(-1000)
        
        # shape: [2, num_envs, num_tracking_bodies, 3]
        self.vis_markers.visualize(
            translations=self.all_marker_pos_w.reshape(-1, 3),
            marker_indices=self.marker_indices,
        )

class RobotObjectTracking(RobotTracking):
    def __init__(
        self,
        object_asset_name: str, # for finding the object in the scene
        object_body_name: str, # for the body that defines the contact target position
        # for reset
        object_pose_range: Dict[str, Tuple[float, float]] = {
            "x": (-0.0, 0.0),
            "y": (-0.0, 0.0),
            "z": (-0.0, 0.0),
            "roll": (-0., 0.),
            "pitch": (-0., 0.),
            "yaw": (-0., 0.)},
        # for contact rewards
        contact_eef_body_name: List[str] = ["left_wrist_yaw_link", "right_wrist_yaw_link"],
        contact_frc_eef_body_name: List[str | List[str]] = ["left_wrist_(roll|pitch|yaw)_link", "right_wrist_(roll|pitch|yaw)_link"],
        ## offset from object to contact target position (global default, used if per-agent not specified)
        contact_target_pos_offset: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        ## offset from end effector (global default, used if per-agent not specified)
        contact_eef_pos_offset: List[Tuple[float, float, float]] = [(0.1, 0.0, 0.0), (0.1, 0.0, 0.0)],
        ## per-agent config (optional, overrides global defaults)
        agent_0: DictConfig = None,
        agent_1: DictConfig = None,
        agent_2: DictConfig = None,
        agent_3: DictConfig = None,
        # base scale of the object asset; consumed at scene setup (envs/locomotion.py), accepted here so that it is not
        # forwarded to RobotTracking.__init__
        object_scale=None,
        # Skill-library training (scripts/skill_data/build_training_chains.py): path to skill_boxes.json. Requires
        # randomization.body_scale.scale_choices = the boxes' scales (same order). Per env: RSI window = its box's
        # segment of the concatenated motion, contact targets of its box, box_spec = [x, y, z, nominal mass].
        skill_boxes: str | None = None,
        **kwargs
    ):
        super().__init__(**kwargs, call_update=False)

        self.object_asset_name = object_asset_name
        self.object = self.env.scene.rigid_objects[object_asset_name]

        self.object_body_id_asset = self.object.body_names.index(object_body_name)
        self.object_body_id_motion = self.datasets[0].body_names.index(object_asset_name)

        pose_range_list = [object_pose_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z", "roll", "pitch", "yaw"]]
        self.object_pose_range = torch.tensor(pose_range_list, device=self.device)

        if self.replay_motion:
            self.object_pose_range.fill_(0.0)
            self.object_init_joint_pos_noise = 0.0
            self.object_init_joint_vel_noise = 0.0

        # setup contact body indices (per agent)
        assert len(contact_eef_body_name) == len(contact_target_pos_offset) == len(contact_eef_pos_offset), \
            "contact_eef_body_name, contact_target_pos_offset, and contact_eef_pos_offset must have the same length"
        self.num_eefs = len(contact_eef_body_name)
        self.contact_eef_body_indices_asset = [self.assets[0].body_names.index(name) for name in contact_eef_body_name]

        # Per-agent contact sensors: eef_filtered_sensor_list[agent_idx][eef_idx][sensor_idx]
        self.eef_filtered_sensor_list: List[List[List[ContactSensor]]] = []
        self.eef_filtered_sensor_indices_list: List[List[List[int]]] = []

        for agent_idx in range(self.num_agents):
            agent_sensors = []
            agent_sensor_indices = []
            for eef_name in contact_eef_body_name:
                eef_names = self.assets[agent_idx].find_bodies(eef_name)[1]
                sensors_for_this_eef = []
                sensor_indices_for_this_eef = []
                for eef_name_resolved in eef_names:
                    # Sensor naming: robot_{agent_idx}_{eef_name}_{object_asset_name}_contact_forces
                    eef_sensor_name = f"robot_{agent_idx}_{eef_name_resolved}_{object_asset_name}_contact_forces"
                    eef_sensor_filtered = self.env.scene.sensors[eef_sensor_name]
                    sensors_for_this_eef.append(eef_sensor_filtered)
                    sensor_indices_for_this_eef.append(eef_sensor_filtered.body_names.index(eef_name_resolved))
                agent_sensors.append(sensors_for_this_eef)
                agent_sensor_indices.append(sensor_indices_for_this_eef)
            self.eef_filtered_sensor_list.append(agent_sensors)
            self.eef_filtered_sensor_indices_list.append(agent_sensor_indices)

        # Contact data uses num_physical_envs because the object is shared across agents
        # within each physical environment
        num_physical_envs = self.num_physical_envs

        # Collect per-agent configs (agent_0, agent_1, ...)
        agent_configs = [agent_0, agent_1, agent_2, agent_3][:self.num_agents]

        # Build per-agent offset lists
        self.contact_target_pos_offset_list: List[torch.Tensor] = []
        self.contact_eef_pos_offset_list: List[torch.Tensor] = []

        for agent_idx in range(self.num_agents):
            agent_cfg = agent_configs[agent_idx]

            # Use per-agent config if available, otherwise fall back to global default
            if agent_cfg is not None and hasattr(agent_cfg, 'contact_target_pos_offset'):
                target_offset = list(agent_cfg.contact_target_pos_offset)
            else:
                target_offset = contact_target_pos_offset

            if agent_cfg is not None and hasattr(agent_cfg, 'contact_eef_pos_offset'):
                eef_offset = list(agent_cfg.contact_eef_pos_offset)
            else:
                eef_offset = contact_eef_pos_offset

            target_tensor = torch.tensor(target_offset, device=self.device).repeat(num_physical_envs, 1, 1)
            eef_tensor = torch.tensor(eef_offset, device=self.device).repeat(num_physical_envs, 1, 1)

            self.contact_target_pos_offset_list.append(target_tensor)
            self.contact_eef_pos_offset_list.append(eef_tensor)

        with torch.device(self.device):
            # Per-agent contact data (per physical env, since contact is computed per agent per physical env)
            self.contact_target_pos_w_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, len(contact_eef_body_name), 3, device=self.device)
                for _ in range(self.num_agents)
            ]
            self.contact_eef_pos_w_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, len(contact_eef_body_name), 3, device=self.device)
                for _ in range(self.num_agents)
            ]
            self.eef_contact_forces_w_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, len(contact_eef_body_name), 3, device=self.device)
                for _ in range(self.num_agents)
            ]
            self.eef_contact_forces_b_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, len(contact_eef_body_name), 3, device=self.device)
                for _ in range(self.num_agents)
            ]

        self.skill_boxes = None
        if skill_boxes is not None:
            self._setup_skill_boxes(skill_boxes)

        scale = getattr(self.object.cfg.spawn, "scale", None)
        if not isinstance(scale, torch.Tensor):
            scale_tensor = torch.ones(num_physical_envs, 3)
            if scale is None:
                pass
            elif isinstance(scale, float):
                scale_tensor[:] = scale
            elif isinstance(scale, tuple):
                scale_tensor[:] = torch.tensor(scale)
            else:
                raise ValueError(f"Invalid scale type: {type(scale)}")
            scale = scale_tensor
        # Apply scale to all agents' target offsets
        for agent_idx in range(self.num_agents):
            self.contact_target_pos_offset_list[agent_idx] *= scale.unsqueeze(1).to(self.device)

        # Load object contact data PER-AGENT — each agent has its own contact
        # timeline (asymmetric handover-style tasks require this). For symmetric
        # datasets (both agent_0/agent_1 npz store the same mask) the resulting
        # per-agent tensors are bit-identical, so downstream behaviour is
        # unchanged relative to the previous shared-mask code path.
        self._object_contact_list: List[torch.Tensor] = []
        for agent_idx in range(self.num_agents):
            motion_paths = self.datasets[agent_idx].motion_paths
            assert len(motion_paths) == 1, (
                f"Only one motion path is supported for RobotObjectTracking (agent {agent_idx})"
            )
            motion_data = np.load(motion_paths[0], allow_pickle=True)
            ac = motion_data["object_contact"]
            self._object_contact_list.append(
                torch.tensor(ac, device=self.device, dtype=torch.bool)
            )
        self._init_debug_draw()
        self.update()
    
    def _setup_skill_boxes(self, path: str):
        import json, os
        import active_adaptation
        if not os.path.isabs(path):   # relative to the repo root, like data_path
            path = os.path.join(os.path.dirname(os.path.dirname(active_adaptation.__file__)), path)
        meta = json.load(open(path))
        target_fps = int(1 / self.env.step_dt)
        assert meta["fps"] == target_fps, f"skill_boxes fps {meta['fps']} != env fps {target_fps} (windows are in frames)"
        if "contact_eef_pos_offset" in meta:
            expected_offset = torch.tensor(meta["contact_eef_pos_offset"], device=self.device)
            for offsets in self.contact_eef_pos_offset_list:
                if not torch.allclose(offsets, expected_offset.expand_as(offsets)):
                    raise ValueError("Task eef offsets do not match the reference's contact_eef_pos_offset; regenerate the reference or use matching offsets")
        boxes = meta["boxes"]
        ids = getattr(self.object.cfg.spawn, "scale_choice_ids", None)
        assert ids is not None, "skill_boxes requires randomization.body_scale.scale_choices"
        choices = torch.tensor(self.object.cfg.spawn.scale_choices, dtype=torch.float32)
        box_scales = torch.tensor([b["scale"] for b in boxes], dtype=torch.float32)
        assert choices.shape == box_scales.shape and torch.allclose(choices, box_scales, atol=1e-4), \
            f"scale_choices {choices.tolist()} must match the skill_boxes scales {box_scales.tolist()}"
        ids = ids.to(self.device)
        assert len(ids) == self.num_physical_envs
        total = int(self.datasets[0].lengths[0])
        assert self.datasets[0].num_motions == 1 and boxes[-1]["window"][1] == total - 1, \
            f"skill_boxes windows do not cover the motion ({boxes[-1]['window'][1] + 1} vs {total} frames)"
        self.skill_boxes = boxes
        self.box_ids = ids
        self.box_spec = torch.tensor([b["size"] + [b["mass"]] for b in boxes], device=self.device)[ids]
        self.rsi_window = torch.tensor([b["window"] for b in boxes], device=self.device)[ids]
        self.rsi_guard = int(self.env.max_episode_length) + int(self.future_steps[-1])
        self.replay_motion_t[:] = self.rsi_window[:, 0] - 1
        # contact targets are given in metres for each box; express them in units of the box's nominal scale so the
        # per-env scale (nominal x jitter) multiplied in below yields metres x jitter
        for agent_idx in range(self.num_agents):
            tgt = torch.tensor([b["contact_targets"][agent_idx] for b in boxes], dtype=torch.float32) / box_scales[:, None, :]
            assert tgt.shape[1] == self.num_eefs
            self.contact_target_pos_offset_list[agent_idx] = tgt.to(self.device)[ids].clone()
        counts = torch.bincount(ids, minlength=len(boxes)).tolist()
        print(f"[skill_boxes] {[b['name'] for b in boxes]} envs per box {counts}, rsi_guard {self.rsi_guard} frames")

    def sample_init(self, env_ids) -> List[torch.Tensor]:
        init_root_states = super().sample_init(env_ids)

        # Object init uses agent_0's motion reset data (object is shared)
        motion_reset = self._motion_resets[0]
        init_object_pos = motion_reset.body_pos_w[:, self.object_body_id_motion].clone()
        init_object_quat = motion_reset.body_quat_w[:, self.object_body_id_motion].clone()

        rand_samples = sample_uniform(self.object_pose_range[:, 0], self.object_pose_range[:, 1], (len(env_ids), 6), device=self.device)

        init_object_pos = init_object_pos + rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        init_object_quat = quat_mul(init_object_quat, orientations_delta)

        init_object_state_w = self.object.data.default_root_state[env_ids]
        init_object_state_w[:, 0:3] = init_object_pos + self.env.scene.env_origins[env_ids]
        init_object_state_w[:, 3:7] = init_object_quat
        init_object_state_w[:, 7:]  = 0.0  # zero velocity

        self.object.write_root_link_pose_to_sim(init_object_state_w[:, 0:7], env_ids=env_ids)
        self.object.write_root_com_velocity_to_sim(init_object_state_w[:, 7:], env_ids=env_ids)

        return init_root_states

    def update(self):
        super().update()
        # Object reference from agent_0's dataset (object is shared)
        future_ref_motion_0 = self.future_ref_motions[0]
        self.ref_object_pos_future_w = future_ref_motion_0.body_pos_w[..., self.object_body_id_motion, :] + self.env.scene.env_origins[:, None, :]
        self.ref_object_quat_future_w = future_ref_motion_0.body_quat_w[..., self.object_body_id_motion, :]
        self.ref_object_pos_w = self.ref_object_pos_future_w[:, 0]
        self.ref_object_quat_w = self.ref_object_quat_future_w[:, 0]
        self.object_pos_w = self.object.data.root_link_pos_w
        self.object_quat_w = self.object.data.root_link_quat_w

        # object pose seen by the observations (physics state)
        self.obs_object_pos_w = self.object.data.root_link_pos_w
        self.obs_object_quat_w = self.object.data.root_link_quat_w

        idx = (self.motion_starts + self.t).unsqueeze(1) + self.future_steps.unsqueeze(0)
        idx.clamp_max_(self.motion_ends.unsqueeze(1) - 1)
        # Per-agent future / current contact — each agent indexes its own tensor
        # so asymmetric handover-style contact schedules work correctly.
        self.ref_object_contact_future_list: List[torch.Tensor] = [
            self._object_contact_list[i][idx] for i in range(self.num_agents)
        ]
        self.ref_object_contact_list: List[torch.Tensor] = [
            fut[:, 0] for fut in self.ref_object_contact_future_list
        ]

        # contact target pos (shared object, same for all agents)
        object_pos_w = self.object.data.body_link_pos_w[:, self.object_body_id_asset]
        object_quat_w = self.object.data.body_link_quat_w[:, self.object_body_id_asset]

        # Per-agent contact eef pos and forces
        for agent_idx in range(self.num_agents):
            asset = self.assets[agent_idx]

            # Contact target pos (per-agent offset on shared object)
            self.contact_target_pos_w_list[agent_idx][:] = object_pos_w.unsqueeze(1) + quat_apply(object_quat_w.unsqueeze(1), self.contact_target_pos_offset_list[agent_idx])

            eef_pos_w = asset.data.body_link_pos_w[:, self.contact_eef_body_indices_asset]
            eef_quat_w = asset.data.body_link_quat_w[:, self.contact_eef_body_indices_asset]
            self.contact_eef_pos_w_list[agent_idx][:] = eef_pos_w + quat_apply(eef_quat_w, self.contact_eef_pos_offset_list[agent_idx])

            self.eef_contact_forces_w_list[agent_idx].zero_()
            for eef_idx, (eef_sensors, eef_sensor_indices) in enumerate(zip(self.eef_filtered_sensor_list[agent_idx], self.eef_filtered_sensor_indices_list[agent_idx])):
                for eef_sensor, eef_sensor_id in zip(eef_sensors, eef_sensor_indices):
                    self.eef_contact_forces_w_list[agent_idx][:, eef_idx] += eef_sensor.data.force_matrix_w[:, eef_sensor_id, 0]

            self.eef_contact_forces_b_list[agent_idx][:] = quat_apply_inverse(object_quat_w.unsqueeze(1), self.eef_contact_forces_w_list[agent_idx])

    def _init_debug_draw(self):
        super()._init_debug_draw()

        
        from isaaclab.markers import VisualizationMarkersCfg, VisualizationMarkers
        import isaaclab.sim as sim_utils
        vis_markers_cfg = VisualizationMarkersCfg(
            prim_path=f"/World/EefContact",
            markers={
                "left": sim_utils.SphereCfg(
                    radius=0.03,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.0, 1.0, 0.3),
                        metallic=1.0,
                    )
                ),
                "right": sim_utils.SphereCfg(
                    radius=0.03,
                    visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=(0.0, 0.3, 1.0),
                        metallic=1.0,
                    )
                ),
            }
        )
        self.eef_contact_markers = VisualizationMarkers(vis_markers_cfg)
        # Visualize all agents
        num_physical_envs = self.num_physical_envs
        # [0, 1] for each (env, eef) pair, repeated for all agents
        self.eef_contact_markers_indices = [0, 1] * (num_physical_envs * self.num_eefs * self.num_agents)
        # Shape: [num_agents, num_physical_envs, 2, num_eefs, 3]
        # 2 = eef position + target position
        self.eef_contact_markers_pos_w = torch.zeros(
            self.num_agents, num_physical_envs, 2, self.num_eefs, 3, device=self.device
        )

    def debug_draw(self):
        super().debug_draw()


        # Visualize all agents
        for agent_idx in range(self.num_agents):
            self.eef_contact_markers_pos_w[agent_idx, :, 0, :, :] = self.contact_eef_pos_w_list[agent_idx]
            self.eef_contact_markers_pos_w[agent_idx, :, 1, :, :] = self.contact_target_pos_w_list[agent_idx]

        # Hide markers PER-AGENT when that specific agent is not in contact —
        # agent_0's markers follow agent_0's mask, agent_1's markers follow
        # agent_1's mask (matters for asymmetric handover-style contact
        # schedules; for symmetric datasets both masks are identical so
        # visualisation is unchanged relative to the pre-refactor code path).
        # eef_contact_markers_pos_w shape: [num_agents, N, 2 (eef/target), num_eef, 3]
        per_agent_range = torch.stack(self.ref_object_contact_list, dim=0)  # [num_agents, N, num_eef]
        out_of_range_mask = ~per_agent_range[:, :, None, :, None].expand_as(self.eef_contact_markers_pos_w)
        self.eef_contact_markers_pos_w[out_of_range_mask] = -1000.0

        self.eef_contact_markers.visualize(
            translations=self.eef_contact_markers_pos_w.view(-1, 3),
            marker_indices=self.eef_contact_markers_indices,
        )

        # Visualize contact forces (all agents)
        for agent_idx in range(self.num_agents):
            self.env.debug_draw.vector(
                self.contact_eef_pos_w_list[agent_idx].reshape(-1, 3),
                self.eef_contact_forces_w_list[agent_idx].reshape(-1, 3) / 80,
                color=(1.0, 1.0, 1.0, 1.0),
                size=4.0,
            )

        # Visualize contact eef → target lines (all agents, every frame)
        for agent_idx in range(self.num_agents):
            self.env.debug_draw.vector(
                self.contact_eef_pos_w_list[agent_idx].view(-1, 3),
                (self.contact_target_pos_w_list[agent_idx] - self.contact_eef_pos_w_list[agent_idx]).view(-1, 3),
                color=(0, 1, 0, 1),
                size=4.0,
            )
