from active_adaptation.envs.mdp.commands.hdmi.command import RobotTracking, RobotObjectTracking
from active_adaptation.envs.mdp.base import Observation as BaseObservation
from typing import List
import warnings

import torch
from isaaclab.utils.math import (
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    quat_conjugate,
    matrix_from_quat,
    yaw_quat,
    wrap_to_pi
)
from active_adaptation.utils.math import batchify
quat_apply_inverse = batchify(quat_apply_inverse)
quat_apply = batchify(quat_apply)

RobotTrackObservation = BaseObservation[RobotTracking]


def concat_b1(tensors: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate per-agent tensors into B1 format [agent_0_all_envs, agent_1_all_envs, ...]."""
    return torch.cat(tensors, dim=0)

class ref_joint_pos_future(RobotTrackObservation):
    def compute(self):
        results = []
        num_physical_envs = self.num_physical_envs
        for agent_idx in range(self.num_agents):
            results.append(self.command_manager.ref_joint_pos_future_list[agent_idx].view(num_physical_envs, -1))
        return concat_b1(results)


class ref_root_pos_future_b(RobotTrackObservation):
    """
    Reference root position in robot root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        num_future_steps = self.command_manager.num_future_steps
        self.ref_root_pos_future_b_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, num_future_steps, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_root_pos_future_w = self.command_manager.ref_root_pos_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, 3]
            robot_root_pos_w = self.command_manager.robot_root_pos_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_pos_future_b = quat_apply_inverse(robot_root_quat_w, ref_root_pos_future_w - robot_root_pos_w)
            self.ref_root_pos_future_b_list[agent_idx] = ref_root_pos_future_b

    def compute(self):
        results = [self.ref_root_pos_future_b_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)
    
class ref_root_ori_future_b(RobotTrackObservation):
    """
    Reference root orientation in robot root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        num_future_steps = self.command_manager.num_future_steps
        self.ref_root_ori_future_b_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, num_future_steps, 2, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_root_quat_future_w = self.command_manager.ref_root_quat_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, 4]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_quat_future_b = quat_mul(
                quat_conjugate(robot_root_quat_w).expand_as(ref_root_quat_future_w),
                ref_root_quat_future_w
            )
            ref_root_ori_future_b = matrix_from_quat(ref_root_quat_future_b)
            self.ref_root_ori_future_b_list[agent_idx] = ref_root_ori_future_b[:, :, :2, :]

    def compute(self):
        results = [self.ref_root_ori_future_b_list[i].reshape(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

class ref_body_pos_future_local(RobotTrackObservation):
    """
    Reference body position in motion root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ref_body_pos_future_local_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, self.command_manager.num_tracking_bodies, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_pos_future_w = self.command_manager.ref_body_pos_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, num_tracking_bodies, 3]
            ref_root_pos_w = self.command_manager.ref_root_pos_w_list[agent_idx][:, None, None, :].clone()  # shape: [num_envs, 1, 1, 3]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, None, :]  # shape: [num_envs, 1, 1, 4]

            ref_root_pos_w[..., 2] = 0.0
            ref_root_quat_w = yaw_quat(ref_root_quat_w)

            ref_body_pos_future_local = quat_apply_inverse(ref_root_quat_w, ref_body_pos_future_w - ref_root_pos_w)
            self.ref_body_pos_future_local_list[agent_idx] = ref_body_pos_future_local

    def compute(self):
        results = [self.ref_body_pos_future_local_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)


class diff_body_pos_future_local(RobotTrackObservation):
    """
    Reference body position in each motion root frame - Robot body position in robot root frame.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_body_pos_future_local_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, self.command_manager.num_tracking_bodies, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_pos_future_w = self.command_manager.ref_body_pos_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, num_tracking_bodies, 3]
            ref_root_pos_w = self.command_manager.ref_root_pos_w_list[agent_idx][:, None, None, :].clone()  # shape: [num_envs, 1, 1, 3]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, None, :]  # shape: [num_envs, 1, 1, 4]

            robot_body_pos_w = self.command_manager.robot_body_pos_w_list[agent_idx]  # shape: [num_envs, num_tracking_bodies, 3]
            robot_root_pos_w = self.command_manager.robot_root_pos_w_list[agent_idx][:, None, :].clone()  # shape: [num_envs, 1, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_pos_w[..., 2] = 0.0
            robot_root_pos_w[..., 2] = 0.0
            ref_root_quat_w = yaw_quat(ref_root_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_body_pos_future_local = quat_apply_inverse(ref_root_quat_w, ref_body_pos_future_w - ref_root_pos_w)
            robot_body_pos_local = quat_apply_inverse(robot_root_quat_w, robot_body_pos_w - robot_root_pos_w)

            self.diff_body_pos_future_local_list[agent_idx] = ref_body_pos_future_local - robot_body_pos_local.unsqueeze(1)

    def compute(self):
        results = [self.diff_body_pos_future_local_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)
    
class diff_body_lin_vel_future_local(RobotTrackObservation):
    """
    Reference body linear velocity in motion root frame - Robot body linear velocity in robot root frame.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_body_lin_vel_future_local_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, self.command_manager.num_tracking_bodies, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_lin_vel_future_w = self.command_manager.ref_body_lin_vel_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, num_tracking_bodies, 3]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, None, :]  # shape: [num_envs, 1, 1, 4]
            robot_body_lin_vel_w = self.command_manager.robot_body_lin_vel_w_list[agent_idx]  # shape: [num_envs, num_tracking_bodies, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_quat_w = yaw_quat(ref_root_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_body_lin_vel_future_local = quat_apply_inverse(ref_root_quat_w, ref_body_lin_vel_future_w)
            robot_body_lin_vel_local = quat_apply_inverse(robot_root_quat_w, robot_body_lin_vel_w)

            self.diff_body_lin_vel_future_local_list[agent_idx] = ref_body_lin_vel_future_local - robot_body_lin_vel_local.unsqueeze(1)

    def compute(self):
        results = [self.diff_body_lin_vel_future_local_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

    
class diff_body_ori_future_local(RobotTrackObservation):
    """
    Reference body orientation in motion root frame - Robot body orientation in robot root frame.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_body_ori_future_local_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, self.command_manager.num_tracking_bodies, 3, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_quat_future_w = self.command_manager.ref_body_quat_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, num_tracking_bodies, 4]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, None, :]  # shape: [num_envs, 1, 1, 4]
            robot_body_quat_w = self.command_manager.robot_body_quat_w_list[agent_idx]  # shape: [num_envs, num_tracking_bodies, 4]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_quat_w = yaw_quat(ref_root_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_body_quat_future_local = quat_mul(
                quat_conjugate(ref_root_quat_w).expand_as(ref_body_quat_future_w),
                ref_body_quat_future_w
            )
            robot_body_quat_local = quat_mul(
                quat_conjugate(robot_root_quat_w).expand_as(robot_body_quat_w),
                robot_body_quat_w
            ).unsqueeze(1)
            diff_body_quat_future = quat_mul(
                quat_conjugate(robot_body_quat_local).expand_as(ref_body_quat_future_w),
                ref_body_quat_future_local
            )
            self.diff_body_ori_future_local_list[agent_idx] = matrix_from_quat(diff_body_quat_future)

    def compute(self):
        results = [self.diff_body_ori_future_local_list[i][:, :, :, :2, :].reshape(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

class diff_body_ang_vel_future_local(RobotTrackObservation):
    """
    Reference body angular velocity in motion root frame - Robot body angular velocity in robot root frame.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_body_ang_vel_future_local_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, self.command_manager.num_tracking_bodies, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_body_ang_vel_future_w = self.command_manager.ref_body_ang_vel_future_w_list[agent_idx]  # shape: [num_envs, num_future_steps, num_tracking_bodies, 3]
            ref_root_quat_w = self.command_manager.ref_root_quat_w_list[agent_idx][:, None, None, :]  # shape: [num_envs, 1, 1, 4]
            robot_body_ang_vel_w = self.command_manager.robot_body_ang_vel_w_list[agent_idx]  # shape: [num_envs, num_tracking_bodies, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            ref_root_quat_w = yaw_quat(ref_root_quat_w)
            robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_body_ang_vel_future_local = quat_apply_inverse(ref_root_quat_w, ref_body_ang_vel_future_w)
            robot_body_ang_vel_local = quat_apply_inverse(robot_root_quat_w, robot_body_ang_vel_w)

            self.diff_body_ang_vel_future_local_list[agent_idx] = ref_body_ang_vel_future_local - robot_body_ang_vel_local.unsqueeze(1)

    def compute(self):
        results = [self.diff_body_ang_vel_future_local_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

class ref_motion_phase(RobotTrackObservation):
    def compute(self):
        # All agents share the same time, so repeat for each agent
        phase = (self.command_manager.t / self.command_manager.motion_len).unsqueeze(1)
        results = [phase for _ in range(self.num_agents)]
        return concat_b1(results)


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    qw, qx, qy, qz = torch.unbind(quat, dim=-1)
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return yaw

RobotObjectTrackObservation = BaseObservation[RobotObjectTracking]

class ref_contact_pos_b(RobotObjectTrackObservation):
    """
    Reference end-effector target position in robot root frame
    """
    def __init__(self, noise_std: float=0.0, episodic_noise_std: float=0.0, yaw_only: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.noise_std = noise_std
        self.episodic_noise_std = episodic_noise_std
        self.yaw_only = yaw_only
        # Per-agent buffers
        self.ref_contact_pos_b_list: List[torch.Tensor] = [
            torch.zeros_like(self.command_manager.contact_target_pos_w_list[0])
            for _ in range(self.num_agents)
        ]
        self.step_noise_list: List[torch.Tensor] = [
            torch.zeros_like(self.command_manager.contact_target_pos_w_list[0])
            for _ in range(self.num_agents)
        ]
        self.episodic_noise_list: List[torch.Tensor] = [
            torch.zeros_like(self.command_manager.contact_target_pos_w_list[0])
            for _ in range(self.num_agents)
        ]

    def reset(self, env_ids):
        if self.episodic_noise_std > 0.0:
            for agent_idx in range(self.num_agents):
                self.episodic_noise_list[agent_idx][env_ids] = torch.empty(
                    len(env_ids), *self.command_manager.contact_target_pos_w_list[agent_idx].shape[1:], device=self.device
                ).uniform_(-1, 1) * self.episodic_noise_std

    def update(self):
        for agent_idx in range(self.num_agents):
            if self.noise_std > 0.0:
                self.step_noise_list[agent_idx] = torch.randn_like(self.command_manager.contact_target_pos_w_list[agent_idx]).clamp(-3, 3) * self.noise_std

            ref_contact_target_pos_w = self.command_manager.contact_target_pos_w_list[agent_idx]  # shape: [num_envs, n, 3]
            robot_root_pos_w = self.command_manager.robot_root_pos_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            if self.yaw_only:
                robot_root_quat_w = yaw_quat(robot_root_quat_w)

            ref_contact_pos_b = quat_apply_inverse(robot_root_quat_w, ref_contact_target_pos_w - robot_root_pos_w)
            if self.noise_std > 0.0:
                noise = torch.randn_like(ref_contact_pos_b).clamp(-1, 1) * self.noise_std
                ref_contact_pos_b += noise
            self.ref_contact_pos_b_list[agent_idx] = ref_contact_pos_b + self.episodic_noise_list[agent_idx] + self.step_noise_list[agent_idx]

    def compute(self):
        results = [self.ref_contact_pos_b_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

class diff_contact_pos_b(RobotObjectTrackObservation):
    """
    Reference end-effector target position in robot root frame - Robot end-effector position in robot root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_contact_pos_b_list: List[torch.Tensor] = [
            torch.zeros_like(self.command_manager.contact_target_pos_w_list[0])
            for _ in range(self.num_agents)
        ]

    def update(self):
        for agent_idx in range(self.num_agents):
            ref_contact_target_pos_w = self.command_manager.contact_target_pos_w_list[agent_idx]  # shape: [num_envs, n, 3]
            contact_eef_pos_w = self.command_manager.contact_eef_pos_w_list[agent_idx]  # shape: [num_envs, n, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx][:, None, :]  # shape: [num_envs, 1, 4]

            diff_contact_pos_w = ref_contact_target_pos_w - contact_eef_pos_w
            self.diff_contact_pos_b_list[agent_idx] = quat_apply_inverse(robot_root_quat_w, diff_contact_pos_w)

    def compute(self):
        results = [self.diff_contact_pos_b_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)
    

    
    
class object_pos_b(RobotObjectTrackObservation):
    """
    Object position in robot root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.object_pos_b_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        object_pos_w = self.command_manager.obs_object_pos_w  # shape: [num_envs, 3]
        for agent_idx in range(self.num_agents):
            robot_root_pos_w = self.command_manager.robot_root_pos_w_list[agent_idx]  # shape: [num_envs, 3]
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx]  # shape: [num_envs, 4]

            self.object_pos_b_list[agent_idx] = quat_apply_inverse(robot_root_quat_w, object_pos_w - robot_root_pos_w)

    def compute(self):
        results = [self.object_pos_b_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)

class object_ori_b(RobotObjectTrackObservation):
    """
    Object orientation in robot root frame
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.object_ori_b_list: List[torch.Tensor] = [
            torch.zeros(self.num_physical_envs, 3, 3, device=self.device)
            for _ in range(self.num_agents)
        ]

    def update(self):
        object_quat_w = self.command_manager.obs_object_quat_w  # shape: [num_envs, 4]
        for agent_idx in range(self.num_agents):
            robot_root_quat_w = self.command_manager.robot_root_quat_w_list[agent_idx]  # shape: [num_envs, 4]

            object_quat_b = quat_mul(
                quat_conjugate(robot_root_quat_w).expand_as(object_quat_w),
                object_quat_w
            )
            self.object_ori_b_list[agent_idx] = matrix_from_quat(object_quat_b)

    def compute(self):
        results = [self.object_ori_b_list[i].view(self.num_physical_envs, -1) for i in range(self.num_agents)]
        return concat_b1(results)
    


class diff_object_pos_future(RobotObjectTrackObservation):
    """
    Object position in robot root frame - Robot end-effector position in robot root frame
    (Object is shared, so the diff is the same for all agents)
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_object_pos_future_b = torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, 3, device=self.device)

    def update(self):
        ref_object_pos_future_w = self.command_manager.ref_object_pos_future_w  # shape: [num_envs, num_future_steps, 3]
        object_pos_w = self.command_manager.obs_object_pos_w.unsqueeze(1)
        diff_object_pos_future_w = ref_object_pos_future_w - object_pos_w

        object_quat_w = self.command_manager.object.data.root_quat_w.unsqueeze(1)  # shape: [num_envs, 1, 4] (kept as physics for frame rotation)
        self.diff_object_pos_future_b = quat_apply_inverse(object_quat_w, diff_object_pos_future_w)

    def compute(self):
        result = self.diff_object_pos_future_b.view(self.num_physical_envs, -1)
        return concat_b1([result for _ in range(self.num_agents)])

class diff_object_ori_future(RobotObjectTrackObservation):
    """
    Object orientation in robot root frame - Robot end-effector orientation in robot root frame
    (Object is shared, so the diff is the same for all agents)
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.diff_object_ori_future_b = torch.zeros(self.num_physical_envs, self.command_manager.num_future_steps, 3, 3, device=self.device)

    def update(self):
        ref_object_quat_future_w = self.command_manager.ref_object_quat_future_w  # shape: [num_envs, num_future_steps, 4]
        object_quat_w = self.command_manager.obs_object_quat_w.unsqueeze(1)  # shape: [num_envs, 1, 4]

        diff_object_quat_future = quat_mul(
            quat_conjugate(object_quat_w).expand_as(ref_object_quat_future_w),
            ref_object_quat_future_w
        )
        self.diff_object_ori_future_b = matrix_from_quat(diff_object_quat_future)

    def compute(self):
        result = self.diff_object_ori_future_b.view(self.num_physical_envs, -1)
        return concat_b1([result for _ in range(self.num_agents)])


class ref_object_contact_future(RobotObjectTrackObservation):
    def compute(self):
        # Per-agent future contact schedule — agent_0 sees A's upcoming contact
        # frames, agent_1 sees B's own. For symmetric datasets this is
        # equivalent to the previous shared-mask broadcast; for asymmetric
        # handover-style contact, each policy now observes its OWN contact
        # timeline (critical so B's policy learns "prepare to grab at frame
        # 273" rather than being misled by A's "prepare to grab at 198").
        parts = [
            self.command_manager.ref_object_contact_future_list[i].view(self.num_physical_envs, -1)
            for i in range(self.num_agents)
        ]
        return concat_b1(parts)

class box_spec(RobotObjectTrackObservation):
    """Nominal box size and mass of this env's box [x, y, z, mass] (command.skill_boxes), same for all agents."""
    def compute(self):
        return concat_b1([self.command_manager.box_spec for _ in range(self.num_agents)])


