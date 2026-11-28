from active_adaptation.envs.mdp.commands.hdmi.command import RobotTracking, RobotObjectTracking
from active_adaptation.envs.mdp.base import Termination as BaseTermination

import logging
import torch
from typing import List, Optional
from omegaconf import ListConfig
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.math import quat_apply_inverse, yaw_quat, quat_mul, quat_conjugate, axis_angle_from_quat
from active_adaptation.utils.math import batchify
quat_apply_inverse = batchify(quat_apply_inverse)

class _cum_error_mixin:
    def __init__(self, min_steps: int=1, threshold: float=0.25, **kwargs):
        super().__init__(**kwargs)
        self.min_steps = min_steps
        self.threshold = threshold

        with torch.device(self.device):
            # Per-agent error tracking (use num_physical_envs for buffer size)
            self.error_list: List[torch.Tensor] = [
                torch.zeros(self.num_physical_envs) for _ in range(self.num_agents)
            ]
            self.__exceeded_list: List[torch.Tensor] = [
                torch.zeros(self.num_physical_envs, dtype=bool) for _ in range(self.num_agents)
            ]
            self.__cum_steps_list: List[torch.Tensor] = [
                torch.zeros(self.num_physical_envs, dtype=torch.int32) for _ in range(self.num_agents)
            ]

    def update(self):
        for agent_idx in range(self.num_agents):
            self.__exceeded_list[agent_idx] = self.error_list[agent_idx] >= self.threshold
            self.__cum_steps_list[agent_idx][self.__exceeded_list[agent_idx]] += 1
            self.__cum_steps_list[agent_idx][~self.__exceeded_list[agent_idx]] = 0

    def reset(self, env_ids):
        # env_ids are physical environment IDs
        for agent_idx in range(self.num_agents):
            self.__cum_steps_list[agent_idx][env_ids] = 0

    def __call__(self):
        # Get termination mode from config (default: "any")
        mode = getattr(self.env.cfg, "termination_mode", "any")

        if mode == "any":
            # ANY agent exceeds -> env terminates (default behavior)
            terminated_physical = torch.zeros(self.num_physical_envs, dtype=bool, device=self.device)
            for agent_idx in range(self.num_agents):
                terminated_physical |= (self.__cum_steps_list[agent_idx] >= self.min_steps)

        elif mode == "all":
            # ALL agents must exceed -> env terminates
            terminated_physical = torch.ones(self.num_physical_envs, dtype=bool, device=self.device)
            for agent_idx in range(self.num_agents):
                terminated_physical &= (self.__cum_steps_list[agent_idx] >= self.min_steps)

        elif mode.startswith("agent_"):
            # Only specific agent's failure triggers reset
            agent_idx = int(mode.split("_")[1])
            if agent_idx >= self.num_agents:
                raise ValueError(f"termination_mode '{mode}' invalid: only {self.num_agents} agents available")
            terminated_physical = (self.__cum_steps_list[agent_idx] >= self.min_steps)

        elif mode == "never":
            # Never terminate
            terminated_physical = torch.zeros(self.num_physical_envs, dtype=bool, device=self.device)

        else:
            raise ValueError(f"Unknown termination_mode: {mode}. Must be 'any', 'all', 'agent_N', or 'never'")

        # Broadcast to all agents: B1 format [agent_0_all_envs, agent_1_all_envs, ...]
        # Shape: [num_physical_envs * num_agents, 1] = [num_envs, 1]
        return terminated_physical.unsqueeze(-1).repeat(self.num_agents, 1)
        
RobotTrackTermination = BaseTermination[RobotTracking]


class cum_body_pos_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(**kwargs)
        self.body_names = resolve_matching_names(body_names, self.command_manager.tracking_keypoint_names)[1]
        # Per-agent body indices (all agents have same body structure)
        self.body_indices_asset_list = [
            [asset.body_names.index(name) for name in self.body_names]
            for asset in self.command_manager.assets
        ]
        self.body_indices_motion = [self.command_manager.tracking_keypoint_names.index(name) for name in self.body_names]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_pos_w = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]
            robot_body_pos_w = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            # shape: [num_envs, num_tracking_bodies, 3]
            body_pos_error = (ref_body_pos_w - robot_body_pos_w).norm(dim=-1)
            self.error_list[agent_idx][:] = body_pos_error.max(dim=1).values
        super().update()

    
class cum_body_ori_error(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(**kwargs)
        self.body_names = resolve_matching_names(body_names, self.command_manager.tracking_keypoint_names)[1]
        self.body_indices_asset_list = [
            [asset.body_names.index(name) for name in self.body_names]
            for asset in self.command_manager.assets
        ]
        self.body_indices_motion = [self.command_manager.tracking_keypoint_names.index(name) for name in self.body_names]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_quat_w = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]
            robot_body_quat_w = self.command_manager.assets[agent_idx].data.body_link_quat_w[:, self.body_indices_asset_list[agent_idx]]
            # shape: [num_envs, num_tracking_bodies, 3]
            body_quat_diff = quat_mul(quat_conjugate(ref_body_quat_w), robot_body_quat_w)
            body_ori_error = axis_angle_from_quat(body_quat_diff).norm(dim=-1)
            self.error_list[agent_idx][:] = body_ori_error.max(dim=1).values
        super().update()
    
class cum_body_pos_error_local(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(**kwargs)
        self.body_names = resolve_matching_names(body_names, self.command_manager.tracking_keypoint_names)[1]
        self.body_indices_asset_list = [
            [asset.body_names.index(name) for name in self.body_names]
            for asset in self.command_manager.assets
        ]
        self.body_indices_motion = [self.command_manager.tracking_keypoint_names.index(name) for name in self.body_names]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_pos_w = self.command_manager.ref_body_pos_w_list[agent_idx][:, self.body_indices_motion]
            ref_root_pos_w = self.command_manager.ref_root_pos_w_list[agent_idx][:, None, :].clone()
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, :]

            robot_body_pos_w = self.command_manager.assets[agent_idx].data.body_link_pos_w[:, self.body_indices_asset_list[agent_idx]]
            robot_root_pos_w = self.command_manager.assets[agent_idx].data.root_link_pos_w[:, None, :].clone()
            robot_root_quat_w = self.command_manager.assets[agent_idx].data.root_link_quat_w[:, None, :]

            ref_root_pos_w[..., 2] = 0.0
            robot_root_pos_w[..., 2] = 0.0
            ref_root_quat_w = yaw_quat(ref_root_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_body_pos_local = quat_apply_inverse(ref_root_quat_w, ref_body_pos_w - ref_root_pos_w)
            robot_body_pos_local = quat_apply_inverse(robot_root_quat_w, robot_body_pos_w - robot_root_pos_w)

            # shape: [num_envs, num_tracking_bodies, 3]
            body_pos_error = (ref_body_pos_local - robot_body_pos_local).norm(dim=-1)
            self.error_list[agent_idx][:] = body_pos_error.max(dim=1).values
        super().update()
    
class cum_body_ori_error_local(_cum_error_mixin, RobotTrackTermination):
    def __init__(self, body_names: str | List[str] = ".*", **kwargs):
        super().__init__(**kwargs)
        self.body_names = resolve_matching_names(body_names, self.command_manager.tracking_keypoint_names)[1]
        self.body_indices_asset_list = [
            [asset.body_names.index(name) for name in self.body_names]
            for asset in self.command_manager.assets
        ]
        self.body_indices_motion = [self.command_manager.tracking_keypoint_names.index(name) for name in self.body_names]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_quat_w = self.command_manager.ref_body_quat_w_list[agent_idx][:, self.body_indices_motion]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, :]

            robot_body_quat_w = self.command_manager.assets[agent_idx].data.body_link_quat_w[:, self.body_indices_asset_list[agent_idx]]
            robot_root_quat_w = self.command_manager.assets[agent_idx].data.root_link_quat_w[:, None, :]

            ref_root_quat_w = yaw_quat(ref_root_quat_w).expand_as(ref_body_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w).expand_as(robot_body_quat_w)

            ref_body_quat_local = quat_mul(quat_conjugate(ref_root_quat_w), ref_body_quat_w)
            robot_body_quat_local = quat_mul(quat_conjugate(robot_root_quat_w), robot_body_quat_w)

            # shape: [num_envs, num_tracking_bodies, 3]
            body_quat_diff = quat_mul(quat_conjugate(ref_body_quat_local), robot_body_quat_local)
            body_ori_error = axis_angle_from_quat(body_quat_diff).norm(dim=-1)
            self.error_list[agent_idx][:] = body_ori_error.max(dim=1).values
        super().update()
    

RobotObjectTrackTermination = BaseTermination[RobotObjectTracking]


class cum_object_pos_error(_cum_error_mixin, RobotObjectTrackTermination):
    """Terminate when the object stays >= `threshold` metres from its reference
    for `min_steps` consecutive steps.

    Optional linear threshold annealing — OFF by default. Set `threshold_start`
    to enable it; `threshold` is then the FINAL (tightest) value:

        iter <  anneal_start               → threshold_start
        anneal_start <= iter < anneal_end  → linear threshold_start → threshold
        iter >= anneal_end                 → threshold

    `iter` is RUN-RELATIVE: `env.current_iter` minus its value at the first
    `update()` of this process, so every train.py run anneals from 0.
    `env.current_iter` itself is NOT run-relative — loading a checkpoint
    restores the saved `last_iter` (ppo_roa.load_state_dict → env.set_progress),
    so a student finetuned from a teacher starts at the teacher's cumulative
    iteration (e.g. 3900), which would skip the whole schedule. The first
    `update()` is always after that restore: updates only run inside
    `_step()`, and the env is never stepped before the checkpoint is loaded.
    Consequence: resuming from any checkpoint restarts the schedule.

    play.py never advances `env.current_iter`, so the run-relative iter stays
    0 and the threshold is held at `threshold_start`. Disable annealing for
    play with `task.termination.cum_object_pos_error.threshold_start=null`.
    """
    def __init__(
        self,
        threshold_start: Optional[float] = None,
        anneal_start: int = 0,
        anneal_end: int = 0,
        **kwargs,
    ):
        # Consume the annealing kwargs here: the Termination base class raises on any
        # kwarg it does not recognise.
        super().__init__(**kwargs)
        self.threshold_final = self.threshold
        self.threshold_start = threshold_start
        self.anneal_start = int(anneal_start)
        self.anneal_end = int(anneal_end)
        self._last_logged_iter = None
        self._iter_offset = None   # env.current_iter at the first update() of this run
        if self.threshold_start is not None:
            self.threshold_start = float(self.threshold_start)
            if self.anneal_end <= self.anneal_start:
                raise ValueError(
                    f"cum_object_pos_error annealing needs anneal_end > anneal_start, "
                    f"got anneal_start={self.anneal_start}, anneal_end={self.anneal_end}"
                )
            logging.info(
                f"[cum_object_pos_error] threshold annealing ON: "
                f"{self.threshold_start} (iter < {self.anneal_start}) → "
                f"{self.threshold_final} (iter >= {self.anneal_end}), linear"
            )

    def _annealed_threshold(self, it: int) -> float:
        if it < self.anneal_start:
            return self.threshold_start
        if it >= self.anneal_end:
            return self.threshold_final
        frac = (it - self.anneal_start) / (self.anneal_end - self.anneal_start)
        return self.threshold_start + frac * (self.threshold_final - self.threshold_start)

    def update(self):
        if self.threshold_start is not None:
            abs_it = self.env.current_iter
            if self._iter_offset is None:
                self._iter_offset = abs_it
                logging.info(
                    f"[cum_object_pos_error] annealing counts from env iter {abs_it} "
                    f"(run-relative iter 0)"
                )
            it = abs_it - self._iter_offset
            self.threshold = self._annealed_threshold(it)
            if it % 100 == 0 and it != self._last_logged_iter:
                self._last_logged_iter = it
                logging.info(
                    f"[cum_object_pos_error] iter={abs_it} (run-relative {it}) "
                    f"threshold={self.threshold:.4f}"
                )

        # Object is shared, so use the same error for all agents
        ref_object_pos_w = self.command_manager.ref_object_pos_w
        box_pos_w = self.command_manager.object.data.root_link_pos_w
        box_pos_diff = ref_object_pos_w - box_pos_w
        error = box_pos_diff.norm(dim=-1)
        for agent_idx in range(self.num_agents):
            self.error_list[agent_idx][:] = error
        super().update()


class cum_object_ori_error(_cum_error_mixin, RobotObjectTrackTermination):
    def update(self):
        # Object is shared, so use the same error for all agents
        ref_object_quat_w = self.command_manager.ref_object_quat_w
        object_quat_w = self.command_manager.object.data.root_link_quat_w
        box_quat_diff = quat_mul(quat_conjugate(object_quat_w), ref_object_quat_w)
        error = axis_angle_from_quat(box_quat_diff).norm(dim=-1)
        for agent_idx in range(self.num_agents):
            self.error_list[agent_idx][:] = error
        super().update()


class cum_lost_contact_steps(_cum_error_mixin, RobotObjectTrackTermination):
    def __init__(self, pos_thres: float=0.05, frc_thres: float=2.0, threshold: float=1.0, **kwargs):
        super().__init__(threshold=threshold, **kwargs)
        self.pos_thres = pos_thres
        self.frc_thres = frc_thres
        if isinstance(frc_thres, ListConfig):
            self.frc_thres = torch.tensor(frc_thres, device=self.device)

    def update(self):
        for agent_idx in range(self.num_agents):
            eef_pos_diff = self.command_manager.contact_eef_pos_w_list[agent_idx] - self.command_manager.contact_target_pos_w_list[agent_idx]
            eef_frc = self.command_manager.eef_contact_forces_b_list[agent_idx]

            contact_pos = eef_pos_diff.norm(dim=-1) < self.pos_thres
            if isinstance(self.frc_thres, float):
                contact_frc = (eef_frc.norm(dim=-1) >= self.frc_thres)
            else:
                contact_frc = (eef_frc.abs() >= self.frc_thres).all(dim=-1)

            in_contact = contact_pos & contact_frc
            in_range = self.command_manager.ref_object_contact_list[agent_idx]
            lost_contact = (in_range & (~in_contact)).any(dim=-1)
            self.error_list[agent_idx][:] = 2 * lost_contact.float()
        super().update()