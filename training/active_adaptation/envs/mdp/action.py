import logging
import torch
import numpy as np
from typing import Dict, List, Tuple, Union, TYPE_CHECKING
from tensordict import TensorDictBase
import isaaclab.utils.string as string_utils
import active_adaptation.utils.symmetry as symmetry_utils

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from active_adaptation.envs.base import _Env


class ActionManager:

    action_dim: int

    def __init__(self, env):
        self.env: _Env = env
        self.num_agents = self.env.num_agents
        self.assets: List[Articulation] = [self.env.scene[f"robot_{i}"] for i in range(self.num_agents)]
        self.action_buf: torch.Tensor

    def reset(self, env_ids: torch.Tensor):
        pass

    def debug_draw(self):
        pass

    @property
    def num_envs(self):
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device


def delay_curriculum_scale(run_iter: int, start: int, end: int) -> float:
    """Linear 0 -> 1 ramp of the action-delay magnitude over run-relative iterations [start, end)."""
    if run_iter < start:
        return 0.0
    if run_iter >= end:
        return 1.0
    return (run_iter - start) / (end - start)


class JointPosition(ActionManager):
    """Delay curriculum (OFF by default; `delay_curriculum_start/end` = null keeps the original code path):
        delay_env = round(f * randint(min_delay, max_delay)),  f = delay_curriculum_scale(run_iter, start, end)
    so f=0 -> no delay, f=1 -> exactly the original U{min_delay..max_delay}; expected delay grows linearly.
    `run_iter` is RUN-RELATIVE (env.current_iter minus its value at this manager's first __call__), same
    convention as cum_object_pos_error's threshold annealing: a student loaded from a teacher checkpoint
    inherits the teacher's cumulative env.current_iter, so an absolute schedule would be skipped.
    Consequences: every train.py run restarts the schedule; play.py never advances current_iter, so under
    the curriculum play always runs with delay 0 (set the two params to null to play with min/max_delay).
    """
    def __init__(
        self,
        env,
        action_scaling: float | Dict[str, float] = 0.5,
        min_delay: int = 0,
        max_delay: int = 0,
        alpha: float | Tuple[float, float] = 0.5,
        delay_curriculum_start: int | None = None,
        delay_curriculum_end: int | None = None,
        **kwargs,
    ):
        super().__init__(env)
        self.delay_curriculum = None
        if delay_curriculum_start is not None or delay_curriculum_end is not None:
            assert delay_curriculum_start is not None and delay_curriculum_end is not None, \
                "set both delay_curriculum_start and delay_curriculum_end (or neither)"
            assert int(delay_curriculum_end) > int(delay_curriculum_start) >= 0, (delay_curriculum_start, delay_curriculum_end)
            self.delay_curriculum = (int(delay_curriculum_start), int(delay_curriculum_end))
        self._iter_offset = None          # env.current_iter at this manager's first __call__ of this process
        self._last_logged_iter = None
        # Use first asset for joint name resolution (all agents have same joints)
        self.joint_ids, self.joint_names, self.action_scaling = (
            string_utils.resolve_matching_names_values(
                dict(action_scaling), self.assets[0].joint_names
            )
        )
        self.action_scaling = torch.tensor(self.action_scaling, device=self.device)
        self.action_dim = len(self.joint_ids)

        self.min_delay = min_delay if min_delay is not None else 0
        self.max_delay = max_delay if max_delay is not None else 0

        import omegaconf
        if isinstance(alpha, float):
            self.alpha_range = (alpha, alpha)
        elif isinstance(alpha, omegaconf.listconfig.ListConfig):
            self.alpha_range = tuple(alpha)
        else:
            raise ValueError(f"Invalid alpha type: {type(alpha)}")

        # Per-agent buffers stored in lists
        self.default_joint_pos_list: List[torch.Tensor] = [asset.data.default_joint_pos.clone() for asset in self.assets]
        self.offset_list: List[torch.Tensor] = [torch.zeros_like(djp) for djp in self.default_joint_pos_list]

        with torch.device(self.device):
            action_buf_hist = max((self.max_delay - 1) // self.env.decimation + 1, 3)
            num_physical_envs = self.env.num_physical_envs
            # Per-agent action buffers (each has num_physical_envs)
            self.action_buf_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, self.action_dim, action_buf_hist)
                for _ in range(self.num_agents)
            ]
            self.applied_action_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, self.action_dim)
                for _ in range(self.num_agents)
            ]
            self.alpha_list: List[torch.Tensor] = [
                torch.ones(num_physical_envs, 1)
                for _ in range(self.num_agents)
            ]
            self.delay_list: List[torch.Tensor] = [
                torch.zeros(num_physical_envs, 1, dtype=int)
                for _ in range(self.num_agents)
            ]

            # Concatenated versions for external access (B1 format: [agent_0_all, agent_1_all, ...])
            self.action_buf = torch.zeros(self.num_envs, self.action_dim, action_buf_hist)
            self.applied_action = torch.zeros(self.num_envs, self.action_dim)

    def resolve(self, spec):
        return string_utils.resolve_matching_names_values(dict(spec), self.assets[0].joint_names)

    def symmetry_transforms(self):
        transform = symmetry_utils.joint_space_symmetry(self.assets[0], self.joint_names)
        return transform

    def reset(self, env_ids: torch.Tensor):
        for agent_idx in range(self.num_agents):
            self.action_buf_list[agent_idx][env_ids] = 0
            self.applied_action_list[agent_idx][env_ids] = 0

            delay = torch.randint(self.min_delay, self.max_delay + 1, (len(env_ids), 1), device=self.device)
            if self.delay_curriculum is not None:
                delay = torch.round(delay.float() * self._delay_scale()).long()
            self.delay_list[agent_idx][env_ids] = delay
            alpha = torch.empty(len(env_ids), 1, device=self.device).uniform_(
                *self.alpha_range
            )
            self.alpha_list[agent_idx][env_ids] = alpha

        # Update concatenated buffers
        self._update_concatenated_buffers()

    def _delay_scale(self) -> float:
        """Current curriculum factor f in [0,1]; 0 until this manager has been called once (offset unknown)."""
        if self._iter_offset is None:
            return 0.0
        run_iter = int(self.env.current_iter) - self._iter_offset
        f = delay_curriculum_scale(run_iter, *self.delay_curriculum)
        if run_iter % 100 == 0 and run_iter != self._last_logged_iter:
            self._last_logged_iter = run_iter
            lo, hi = round(self.min_delay * f), round(self.max_delay * f)
            logging.info(f"[JointPosition] delay curriculum: env iter={self.env.current_iter} (run-relative {run_iter}) "
                         f"f={f:.3f} -> delay substeps in [{lo}, {hi}]")
        return f

    def _update_concatenated_buffers(self):
        """Update concatenated action_buf and applied_action for external access."""
        num_physical_envs = self.env.num_physical_envs
        for agent_idx in range(self.num_agents):
            start = agent_idx * num_physical_envs
            end = (agent_idx + 1) * num_physical_envs
            self.action_buf[start:end] = self.action_buf_list[agent_idx]
            self.applied_action[start:end] = self.applied_action_list[agent_idx]

    def __call__(self, action: torch.Tensor, substep: int):
        """Apply actions to all agents.

        Args:
            action: Shape [num_envs * num_agents, action_dim] in B1 format
                   (agent_0_all_envs, agent_1_all_envs, ...)
            substep: Current substep index
        """
        if substep == 0:
            if isinstance(action, TensorDictBase):
                action = action["action"]

        if self.delay_curriculum is not None and self._iter_offset is None:
            self._iter_offset = int(self.env.current_iter)
            logging.info(f"[JointPosition] delay curriculum ON: start={self.delay_curriculum[0]} end={self.delay_curriculum[1]} "
                         f"(run-relative), counting from env iter {self._iter_offset}; final range U{{{self.min_delay}..{self.max_delay}}}")
        num_physical_envs = self.env.num_physical_envs
        for agent_idx in range(self.num_agents):
            # Slice action for this agent (B1 format)
            start = agent_idx * num_physical_envs
            end = (agent_idx + 1) * num_physical_envs
            agent_action = action[start:end]

            if substep == 0:
                self.action_buf_list[agent_idx][:, :, 1:] = self.action_buf_list[agent_idx][:, :, :-1]
                self.action_buf_list[agent_idx][:, :, 0] = agent_action

            action_dim = (self.delay_list[agent_idx] - substep + self.env.decimation - 1) // self.env.decimation
            delayed_action = self.action_buf_list[agent_idx].take_along_dim(action_dim.unsqueeze(1), dim=-1)
            self.applied_action_list[agent_idx].lerp_(delayed_action.squeeze(-1), self.alpha_list[agent_idx])

            pos_target = self.default_joint_pos_list[agent_idx] + self.offset_list[agent_idx]
            pos_target[:, self.joint_ids] += self.applied_action_list[agent_idx] * self.action_scaling
            self.assets[agent_idx].set_joint_position_target(pos_target)

        # Update concatenated buffers for external access
        self._update_concatenated_buffers()
        
