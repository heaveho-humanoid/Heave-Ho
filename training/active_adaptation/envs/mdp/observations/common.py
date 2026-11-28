from active_adaptation.envs.mdp.base import Observation
import active_adaptation.utils.symmetry as sym_utils

from isaaclab.utils.math import quat_apply_inverse
import torch
from typing import TYPE_CHECKING, Tuple, List
if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.sensors import ContactSensor


def _get_robot_assets(env) -> "List[Articulation]":
    """Get all robot assets from environment (multi-agent support)."""
    return env.robots


def _concat_b1(tensors: "List[torch.Tensor]") -> torch.Tensor:
    """Concatenate per-agent tensors into B1 format: [agent_0_all_envs, agent_1_all_envs, ...]"""
    return torch.cat(tensors, dim=0)


def random_noise(x: torch.Tensor, std: float):
    return x + torch.randn_like(x).clamp(-3., 3.) * std

class root_ang_vel_history(Observation):
    def __init__(self, env, noise_std: float=0., history_steps: list[int]=[1]):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.noise_std = noise_std
        self.history_steps = history_steps
        buffer_size = max(history_steps) + 1
        # Per-agent buffers
        num_physical_envs = self.env.num_physical_envs
        self.buffer_list = [torch.zeros((num_physical_envs, buffer_size, 3), device=self.device) for _ in self.assets]
        self.update()

    def reset(self, env_ids):
        for asset, buffer in zip(self.assets, self.buffer_list):
            root_ang_vel_b = asset.data.root_ang_vel_b[env_ids]
            root_ang_vel_b = root_ang_vel_b.unsqueeze(1).expand(-1, buffer.shape[1], -1)
            if self.noise_std > 0:
                root_ang_vel_b = random_noise(root_ang_vel_b, self.noise_std)
            buffer[env_ids] = root_ang_vel_b

    def update(self):
        for asset, buffer in zip(self.assets, self.buffer_list):
            root_ang_vel_b = asset.data.root_ang_vel_b
            if self.noise_std > 0:
                root_ang_vel_b = random_noise(root_ang_vel_b, self.noise_std)
            buffer[:] = torch.roll(buffer, 1, dims=1)
            buffer[:, 0] = root_ang_vel_b

    def compute(self) -> torch.Tensor:
        num_physical_envs = self.env.num_physical_envs
        outputs = [buffer[:, self.history_steps].reshape(num_physical_envs, -1) for buffer in self.buffer_list]
        return _concat_b1(outputs)

class projected_gravity_history(Observation):
    def __init__(self, env, noise_std: float=0., history_steps: list[int]=[1]):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.noise_std = noise_std
        self.history_steps = history_steps
        buffer_size = max(history_steps) + 1
        # Per-agent buffers
        num_physical_envs = self.env.num_physical_envs
        self.buffer_list = [torch.zeros((num_physical_envs, buffer_size, 3), device=self.device) for _ in self.assets]
        self.update()

    def reset(self, env_ids):
        for asset, buffer in zip(self.assets, self.buffer_list):
            projected_gravity_b = asset.data.projected_gravity_b[env_ids]
            projected_gravity_b = projected_gravity_b.unsqueeze(1).expand(-1, buffer.shape[1], -1)
            if self.noise_std > 0:
                projected_gravity_b = random_noise(projected_gravity_b, self.noise_std)
                projected_gravity_b = projected_gravity_b / projected_gravity_b.norm(dim=-1, keepdim=True)
            buffer[env_ids] = asset.data.projected_gravity_b[env_ids].unsqueeze(1)

    def update(self):
        for asset, buffer in zip(self.assets, self.buffer_list):
            projected_gravity_b = asset.data.projected_gravity_b
            if self.noise_std > 0:
                projected_gravity_b = random_noise(projected_gravity_b, self.noise_std)
                projected_gravity_b = projected_gravity_b / projected_gravity_b.norm(dim=-1, keepdim=True)
            buffer[:] = torch.roll(buffer, 1, dims=1)
            buffer[:, 0] = projected_gravity_b

    def compute(self):
        num_physical_envs = self.env.num_physical_envs
        outputs = [buffer[:, self.history_steps].reshape(num_physical_envs, -1) for buffer in self.buffer_list]
        return _concat_b1(outputs)

class joint_pos_history(Observation):
    def __init__(
        self,
        env,
        joint_names: str=".*",
        history_steps: list[int]=[1],
        noise_std: float=0.,
        set_to_zero_joint_names: str | None=None
    ):
        super().__init__(env)
        self.history_steps = history_steps
        self.buffer_size = max(history_steps) + 1
        self.noise_std = max(noise_std, 0.)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        from active_adaptation.envs.mdp.action import JointPosition
        action_manager: JointPosition = self.env.action_manager
        # Multi-agent: offset_list is a list of per-agent offsets
        self.offset_list = action_manager.offset_list  # List of [num_physical_envs, J] tensors
        self.joint_ids, self.joint_names = self.asset.find_joints(joint_names)
        self.num_joints = len(self.joint_ids)
        self.joint_ids = torch.tensor(self.joint_ids, device=self.device)
        self.joint_mask = torch.ones(self.num_joints, device=self.device)
        if set_to_zero_joint_names is not None:
            from isaaclab.utils import resolve_matching_names
            set_to_zero_joint_ids, _ = resolve_matching_names(set_to_zero_joint_names, self.joint_names)
            self.joint_mask[set_to_zero_joint_ids] = 0.
        self.joint_mask = self.joint_mask.unsqueeze(0).unsqueeze(0) # [1, 1, J]

        # Per-agent buffers
        num_physical_envs = self.env.num_physical_envs
        shape = (num_physical_envs, self.buffer_size, self.num_joints)
        self.joint_pos_list = [torch.zeros(num_physical_envs, 2, self.num_joints, device=self.device) for _ in self.assets]
        self.buffer_list = [torch.zeros(shape, device=self.device) for _ in self.assets]

    def post_step(self, substep):
        for asset, joint_pos in zip(self.assets, self.joint_pos_list):
            joint_pos[:, substep % 2] = asset.data.joint_pos[:, self.joint_ids]

    def reset(self, env_ids):
        for asset, buffer in zip(self.assets, self.buffer_list):
            buffer[env_ids] = asset.data.joint_pos[env_ids.unsqueeze(1), self.joint_ids.unsqueeze(0)].unsqueeze(1)

    def update(self):
        for joint_pos, buffer in zip(self.joint_pos_list, self.buffer_list):
            buffer[:] = torch.roll(buffer, 1, dims=1)
            pos = joint_pos.mean(1)
            if self.noise_std > 0:
                pos = random_noise(pos, self.noise_std)
            buffer[:, 0] = pos

    def compute(self):
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for agent_idx, (buffer, offset) in enumerate(zip(self.buffer_list, self.offset_list)):
            # Get offset for this agent
            agent_offset = offset[:, self.joint_ids]
            joint_pos = buffer - agent_offset.unsqueeze(1)
            joint_pos = joint_pos * self.joint_mask
            joint_pos_selected = joint_pos[:, self.history_steps]
            outputs.append(joint_pos_selected.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)
 
class prev_actions(Observation):
    def __init__(self, env, steps: int=1, flatten: bool=True, permute: bool=False):
        super().__init__(env)
        self.steps = steps
        self.flatten = flatten
        self.permute = permute
        self.action_manager = self.env.action_manager

    def compute(self):
        # action_buf_list is a list of per-agent action buffers
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for action_buf in self.action_manager.action_buf_list:
            buf = action_buf[:, :, :self.steps].clone()
            if self.permute:
                buf = buf.permute(0, 2, 1)
            if self.flatten:
                outputs.append(buf.reshape(num_physical_envs, -1))
            else:
                outputs.append(buf)
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        assert self.permute
        transform = self.action_manager.symmetry_transforms()
        return transform.repeat(self.steps)


class applied_action(Observation):
    def __init__(self, env):
        super().__init__(env)
        self.action_manager = self.env.action_manager

    def compute(self) -> torch.Tensor:
        # applied_action_list is a list of per-agent applied actions
        num_physical_envs = self.env.num_physical_envs
        outputs = []
        for applied_action in self.action_manager.applied_action_list:
            outputs.append(applied_action.reshape(num_physical_envs, -1))
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        transform = self.action_manager.symmetry_transforms()
        return transform


class applied_torque(Observation):
    def __init__(self, env, joint_names: str=".*"):
        super().__init__(env)
        # Multi-agent support
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.asset: Articulation = self.assets[0]  # reference
        self.joint_ids, self.joint_names = self.asset.find_joints(joint_names)

    def compute(self) -> torch.Tensor:
        outputs = []
        for asset in self.assets:
            applied_efforts = asset.data.applied_torque
            outputs.append(applied_efforts[:, self.joint_ids])
        return _concat_b1(outputs)

    def symmetry_transforms(self):
        transform = sym_utils.joint_space_symmetry(self.asset, self.joint_names)
        return transform


class sonic_base_action(Observation):
    """Frozen NVIDIA SONIC base policy output, expressed in HDMI action units (B1, n_ctrl dims).

    Meant to be the base of the residual actor (put it in an obs group whose name ends with '_'
    so VecNorm leaves it in raw action units, and point cfg.algo.residual_base_key at that group).
    History buffers follow SONIC's own obs semantics: 10 steps oldest->newest, refilled with the
    current state on reset, action history = what the env actually commanded (base + residual),
    converted to SONIC raw-action units.
    """

    def __init__(self, env, ckpt: str | None = None, last_action_mode: str = "commanded"):
        """last_action_mode:
          "commanded" (default, ResMimic semantics): SONIC's action history = the PD target the env actually
                      commanded this step (base + residual; wrists pinned at default), in SONIC raw units.
          "own":      SONIC's action history = its own raw output (exactly what SONIC saw in its own env;
                      used for bit-level validation against the standalone adapter).
        """
        super().__init__(env)
        assert last_action_mode in ("commanded", "own"), last_action_mode
        self.last_action_mode = last_action_mode
        from active_adaptation.utils.sonic_base import (
            SonicBase, joint_permutation, SONIC_JOINT_NAMES, SONIC_FUTURE_OFFSETS, SONIC_HISTORY_LEN, DEFAULT_CKPT,
        )
        self.assets: List[Articulation] = _get_robot_assets(self.env)
        self.model = SonicBase(ckpt or DEFAULT_CKPT).to(self.device)
        am = self.env.action_manager
        cm = self.command_manager
        P = self.env.num_physical_envs
        H = SONIC_HISTORY_LEN
        self.H = H
        # articulation order -> SONIC order (identity for the G1 URDF, computed anyway)
        self.perm = joint_permutation(self.assets[0].joint_names).to(self.device)
        for a in self.assets[1:]:
            assert list(a.joint_names) == list(self.assets[0].joint_names)
        # HDMI-controlled joints: index into SONIC order
        self.ctrl_in_sonic = torch.tensor([SONIC_JOINT_NAMES.index(n) for n in am.joint_names], device=self.device)
        self.action_scaling = am.action_scaling.to(self.device)                              # (n_ctrl,)
        self.hdmi_default_list = [djp[:, self.perm].to(self.device) for djp in am.default_joint_pos_list]  # (P,29) SONIC order
        self.perm_motion = [joint_permutation(ds.joint_names).to(self.device) for ds in cm.datasets]
        self.pelvis_idx = [ds.body_names.index("pelvis") for ds in cm.datasets]
        self.future_offsets = torch.tensor(SONIC_FUTURE_OFFSETS, dtype=torch.long, device=self.device)
        z = lambda d: [torch.zeros(P, H, d, device=self.device) for _ in self.assets]
        self.ang_h, self.grav_h, self.jpos_h, self.jvel_h, self.act_h = z(3), z(3), z(29), z(29), z(29)
        self.own_raw = [torch.zeros(P, 29, device=self.device) for _ in self.assets]   # last raw output per agent
        self.reset(torch.arange(P, device=self.device))

    def _state(self, asset):
        d = asset.data
        return d.root_ang_vel_b, d.projected_gravity_b, d.joint_pos[:, self.perm], d.joint_vel[:, self.perm]

    def _commanded_raw(self, agent_idx: int) -> torch.Tensor:
        """This step's commanded PD target (default + a*scale; wrists stay at default) in SONIC raw units."""
        a = self.env.action_manager.action_buf_list[agent_idx][:, :, 0]                      # (P,n_ctrl) raw td["action"]
        target = self.hdmi_default_list[agent_idx].clone()
        target[:, self.ctrl_in_sonic] += a * self.action_scaling
        return self.model.pd_target_to_raw(target)

    def reset(self, env_ids):
        for i, asset in enumerate(self.assets):
            ang, grav, jpos, jvel = self._state(asset)
            self.ang_h[i][env_ids] = ang[env_ids, None].expand(-1, self.H, -1)
            self.grav_h[i][env_ids] = grav[env_ids, None].expand(-1, self.H, -1)
            self.jpos_h[i][env_ids] = jpos[env_ids, None].expand(-1, self.H, -1)
            self.jvel_h[i][env_ids] = jvel[env_ids, None].expand(-1, self.H, -1)
            self.act_h[i][env_ids] = 0.0
            self.own_raw[i][env_ids] = 0.0

    def update(self):
        for i, asset in enumerate(self.assets):
            ang, grav, jpos, jvel = self._state(asset)
            self.ang_h[i] = torch.cat([self.ang_h[i][:, 1:], ang[:, None]], dim=1)
            self.grav_h[i] = torch.cat([self.grav_h[i][:, 1:], grav[:, None]], dim=1)
            self.jpos_h[i] = torch.cat([self.jpos_h[i][:, 1:], jpos[:, None]], dim=1)
            self.jvel_h[i] = torch.cat([self.jvel_h[i][:, 1:], jvel[:, None]], dim=1)
            last = self._commanded_raw(i) if self.last_action_mode == "commanded" else self.own_raw[i]
            self.act_h[i] = torch.cat([self.act_h[i][:, 1:], last[:, None]], dim=1)

    def compute(self) -> torch.Tensor:
        cm = self.command_manager
        outputs = []
        for i, (asset, ds) in enumerate(zip(self.assets, cm.datasets)):
            fd = ds.get_slice(cm.motion_ids, cm.t, steps=self.future_offsets)             # (P,10,...)
            e640 = self.model.build_encoder_input(
                fd.joint_pos[:, :, self.perm_motion[i]], fd.joint_vel[:, :, self.perm_motion[i]],
                fd.body_quat_w[:, :, self.pelvis_idx[i]], asset.data.root_quat_w,
            )
            proprio = self.model.build_proprio(self.ang_h[i], self.jpos_h[i], self.jvel_h[i], self.act_h[i], self.grav_h[i])
            raw = self.model(e640, proprio)                                                # (P,29) SONIC order
            self.own_raw[i] = raw
            target = self.model.raw_to_pd_target(raw)
            hdmi_action = (target[:, self.ctrl_in_sonic] - self.hdmi_default_list[i][:, self.ctrl_in_sonic]) / self.action_scaling
            outputs.append(hdmi_action)
        return _concat_b1(outputs)
