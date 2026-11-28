import torch
import torch.nn as nn
import torch.distributions as D
import warnings
import functools
import torch.utils._pytree as pytree
import copy
import numpy as np

from torchrl.data import CompositeSpec, TensorSpec
from torchrl.modules import ProbabilisticActor
from torchrl.envs.transforms import TensorDictPrimer
from tensordict import TensorDict
from tensordict.nn import (
    TensorDictModuleBase, 
    TensorDictModule as Mod, 
    TensorDictSequential as Seq
)
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field
from typing import Union, List
from collections import OrderedDict

from ..utils.valuenorm import ValueNorm1, ValueNormFake
from ..modules.distributions import IndependentNormal
from ..modules.rnn import set_recurrent_mode
from .common import *

torch.set_float32_matmul_precision('high')


def _sanitize_grads(params):
    """Replace NaN/Inf in gradients with 0 to prevent weight corruption.
    Called before clip_grad_norm_ + opt.step() so any pathological gradient
    is silently dropped instead of poisoning the model weights."""
    for p in params:
        if p.grad is not None:
            torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)


OBJECT_KEY = "object"
OBJECT_W_KEY = "object_w"
REF_JPOS_KEY = "ref_joint_pos_"
PRIV_FEATURE_KEY = "priv_feature"
PRIV_PRED_KEY = "priv_pred"

@dataclass
class PPOConfig:
    _target_: str = "active_adaptation.learning.ppo.ppo_roa.PPOROA"
    name: str = "ppo_roa"
    train_every: int = 32
    ppo_epochs: int = 3
    num_minibatches: int = 8
    clip_param: float = 0.2
    gamma: float = 0.99
    lmbda: float = 0.95

    enable_residual_distillation: bool = True
    distill_with_priv_pred: bool = False
    # Residual actor base: obs group holding the base action (name must end with '_' so VecNorm skips it).
    # "ref_joint_pos_" = HDMI default (reference joint targets); "sonic_base_action_" = frozen SONIC.
    residual_base_key: str = REF_JPOS_KEY
    # Give the student (actor_adapt) the same residual base. Needed when the base is a real deployable
    # policy (SONIC). Default False = HDMI behaviour (student absorbs the base via distillation).
    student_with_residual: bool = False

    normalize_ratio: bool = False

    # lr linear schedule or adaptive lr
    lr: float = 3e-4

    desired_kl: float | None = 0.01 # None

    # entropy coef schedule
    entropy_coef_start: float = 0.001
    entropy_coef_end: float = 0.001
    entropy_decay_iters: int = 1000

    init_noise_scale: float = 1.0
    load_noise_scale: float | None = 0.5

    clip_neg_reward: bool = False

    normalize_before_sum: bool = False

    layer_norm: Union[str, None] = "before"
    value_norm: bool = False

    latent_dim: int = 256
    adapt_module_input_cmd: bool = True

    max_grad_norm: float = 1.0

    clip_adv: float | None = None
    phase: str = "train"
    vecnorm: Union[str, None] = None
    checkpoint_path: Union[str, None] = None
    in_keys: List[str] = (CMD_KEY, OBS_KEY, OBJECT_KEY, OBS_PRIV_KEY, OBJECT_W_KEY)

    # Multi-agent independent networks
    # True = each agent has its own network (no parameter sharing)
    # False = all agents share one network (parameter sharing, default)
    independent_networks: bool = False

    # Critic type: "mappo" = Multi-Agent PPO (centralized critic, global obs = all agents' obs concatenated,
    # per-agent value output). This is the only supported type.
    mappo_type: str = "mappo"

cs = ConfigStore.instance()
# MAPPO entries (centralized critic with global obs)
cs.store("mappo_roa_train", node=PPOConfig(phase="train", vecnorm="train", entropy_coef_start=0.001, entropy_coef_end=0.001, mappo_type="mappo"), group="algo")
cs.store("mappo_roa_finetune", node=PPOConfig(phase="finetune", vecnorm="eval", entropy_coef_start=0.001, entropy_coef_end=0.001, mappo_type="mappo"), group="algo")

class MultiAgentRolloutPolicy(TensorDictModuleBase):
    """
    Wrapper policy for multi-agent independent networks.

    Takes B1 format input [num_physical_envs * num_agents, ...]
    and processes each agent's data through its own network.

    Data flow:
    1. Split input tensordict by agent (B1 -> per-agent)
    2. Run each agent's network independently
    3. Concatenate results back to B1 format
    """

    def __init__(
        self,
        agent_policies: List[TensorDictModuleBase],
        num_physical_envs: int,
        num_agents: int,
        out_keys: List[str],
    ):
        super().__init__()
        self.agent_policies = nn.ModuleList(agent_policies)
        self.num_physical_envs = num_physical_envs
        self.num_agents = num_agents
        self.out_keys = out_keys
        self.in_keys = []  # Will be populated from agent_policies

    def forward(self, tensordict: TensorDict) -> TensorDict:
        N = self.num_physical_envs

        # Split tensordict by agent
        agent_outputs = []
        for i, policy in enumerate(self.agent_policies):
            # Slice agent i's data: [i*N : (i+1)*N]
            agent_td = tensordict[i * N : (i + 1) * N]
            # Run agent's policy
            agent_out = policy(agent_td)
            agent_outputs.append(agent_out)

        # Concatenate outputs back to B1 format
        # For each output key, stack the agent outputs
        for key in self.out_keys:
            values = []
            for agent_out in agent_outputs:
                val = agent_out.get(key, None)
                if val is not None:
                    values.append(val)
            if values:
                # Concatenate along batch dimension
                concat_val = torch.cat(values, dim=0)
                tensordict.set(key, concat_val)

        return tensordict


class MAPPOCritic(nn.Module):
    """Centralized MAPPO critic with per-agent value output.

    Input: global_obs [..., global_dim], agent_index [...]
    Output: per-agent state_value [..., num_reward_groups]

    The MLP outputs values for ALL agents, then gather selects
    the value corresponding to each row's agent_index.
    """
    def __init__(self, num_agents, num_reward_groups):
        super().__init__()
        self.mlp = nn.Sequential(
            make_mlp([512, 256, 128]),
            nn.LazyLinear(num_agents * num_reward_groups)
        )
        self.num_agents = num_agents
        self.num_reward_groups = num_reward_groups

    def forward(self, global_obs, agent_index):
        raw = self.mlp(global_obs)  # [..., num_agents * num_reward_groups]
        per_agent = raw.view(*raw.shape[:-1], self.num_agents, self.num_reward_groups)
        # agent_index: [...] → [..., 1, num_reward_groups] for gather on dim=-2
        idx = agent_index.long().unsqueeze(-1).unsqueeze(-1)  # [..., 1, 1]
        idx = idx.expand(*idx.shape[:-1], self.num_reward_groups)  # [..., 1, num_reward_groups]
        selected = per_agent.gather(-2, idx).squeeze(-2)  # [..., num_reward_groups]
        return selected


class RefJointPos(nn.Module):
    """action = residual_base + residual. Module-level so exported policies are picklable."""
    def forward(self, ref_jpos, action):
        return (ref_jpos + action,)


class DummyRefJointPos(nn.Module):
    def forward(self, ref_jpos, action):
        return action


class PPOROA(TensorDictModuleBase):
    train_in_keys = [CMD_KEY, OBS_KEY, OBS_PRIV_KEY, ACTION_KEY,
                     "adv", "ret", "is_init", "sample_log_prob", "step_count"]

    def __init__(
        self,
        cfg: PPOConfig,
        observation_spec: CompositeSpec,
        action_spec: CompositeSpec,
        reward_spec: TensorSpec,
        device,
        env
    ):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.observation_spec = observation_spec
        assert self.cfg.phase in ["train", "finetune"]
        assert self.cfg.mappo_type == "mappo"

        # === Multi-agent support ===
        self.num_agents = getattr(env, "num_agents", 1)
        self.num_physical_envs = getattr(env, "num_physical_envs", env.num_envs)
        self.use_independent_networks = cfg.independent_networks and self.num_agents > 1

        self.entropy_coef = self.cfg.entropy_coef_start
        self.desired_kl = cfg.desired_kl
        self.clip_param = self.cfg.clip_param

        self.critic_loss_fn = nn.MSELoss(reduction="none")
        self.adapt_loss_fn = nn.MSELoss(reduction="none")
        self.rec_loss = nn.MSELoss(reduction="none")
        self.gae = GAE(gamma=self.cfg.gamma, lmbda=self.cfg.lmbda)
        self.reward_groups = [k for k in env.cfg.reward.keys() if env.cfg.reward[k] is not None]
        self.num_reward_groups = len(self.reward_groups)
        self.reward_scales = torch.ones(self.num_reward_groups, device=self.device)
        self.reward_scales /= self.reward_scales.sum()

        if cfg.value_norm:
            value_norm_cls = ValueNorm1
        else:
            value_norm_cls = ValueNormFake
        self.value_norm_cls = value_norm_cls

        object.__setattr__(self, "env", env)

        self.action_dim = action_spec.shape[-1]
        self.joint_names = env.action_manager.joint_names

        if observation_spec.get("command_", None) is not None:
            global CMD_KEY
            CMD_KEY = "command_"

        # Determine input keys for different modules
        encoder_priv_in_keys = [OBS_PRIV_KEY]
        adapt_module_in_keys = [OBS_KEY]
        critic_in_keys = [OBS_PRIV_KEY, OBS_KEY, CMD_KEY]
        if self.cfg.adapt_module_input_cmd:
            adapt_module_in_keys.append(CMD_KEY)
        if observation_spec.get(OBJECT_KEY, None) is not None:
            encoder_priv_in_keys.append(OBJECT_KEY)
            adapt_module_in_keys.append(OBJECT_KEY)
            critic_in_keys.append(OBJECT_KEY)

        self.encoder_priv_in_keys = encoder_priv_in_keys
        self.adapt_module_in_keys = adapt_module_in_keys
        self.critic_in_keys = critic_in_keys

        self.dist_cls = IndependentNormal
        self.dist_keys = IndependentNormal.dist_keys

        # Determine residual module class
        self.use_residual_module = (cfg.phase == "train" and cfg.enable_residual_distillation) or cfg.student_with_residual
        if self.use_residual_module:
            assert cfg.residual_base_key in observation_spec, f"{cfg.residual_base_key} should be in observation_spec"
            self.residual_module_cls = RefJointPos
        else:
            self.residual_module_cls = DummyRefJointPos

        if self.use_independent_networks:
            self._init_independent_networks(observation_spec)
        else:
            self._init_shared_networks(observation_spec)

        self.num_updates = 0

    def _build_encoder_priv(self):
        """Build a single encoder_priv module."""
        latent_dim = self.cfg.latent_dim
        return Seq(
            CatTensors(self.encoder_priv_in_keys, "_encoder_priv_inp", del_keys=False, sort=False),
            Mod(nn.Sequential(make_mlp([latent_dim]), nn.LazyLinear(latent_dim)), "_encoder_priv_inp", PRIV_FEATURE_KEY),
            selected_out_keys=[PRIV_FEATURE_KEY]
        ).to(self.device)

    def _build_adapt_module(self):
        """Build a single adapt_module."""
        latent_dim = self.cfg.latent_dim
        return Seq(
            CatTensors(self.adapt_module_in_keys, "_adapt_inp", del_keys=False, sort=False),
            Mod(nn.Sequential(make_mlp([latent_dim, latent_dim]), nn.LazyLinear(latent_dim)), "_adapt_inp", [PRIV_PRED_KEY]),
            selected_out_keys=[PRIV_PRED_KEY],
        ).to(self.device)

    def _build_actor(self, in_keys: List[str], with_residual: bool = False) -> ProbabilisticActor:
        """Build a single actor module."""
        actor_modules = [
            CatTensors(in_keys, "_actor_inp", del_keys=False, sort=False),
            Mod(make_mlp([512, 256, 256]), ["_actor_inp"], ["_actor_feature"]),
            Mod(Actor(self.action_dim, init_noise_scale=self.cfg.init_noise_scale, load_noise_scale=self.cfg.load_noise_scale), ["_actor_feature"], self.dist_keys)
        ]
        if with_residual:
            residual_module = Mod(self.residual_module_cls(), [self.cfg.residual_base_key, "loc"], ["loc"])
            actor_modules.append(residual_module)
        actor_module = Seq(*actor_modules)
        return ProbabilisticActor(
            module=actor_module,
            in_keys=self.dist_keys,
            out_keys=[ACTION_KEY],
            distribution_class=self.dist_cls,
            return_log_prob=True
        ).to(self.device)

    def _build_global_obs(self, tensordict: TensorDict) -> torch.Tensor:
        """Build global obs for MAPPO: concatenate all agents' obs. Must be called before shuffle."""
        N = self.num_physical_envs
        num_agents = self.num_agents
        batch_shape = tensordict.batch_size
        available_keys = list(tensordict.keys())

        all_parts = []
        for key in self.critic_in_keys:
            if key not in available_keys:
                continue
            tensor = tensordict[key]
            agent_obs_list = [tensor[i * N : (i + 1) * N] for i in range(num_agents)]
            all_parts.append(torch.cat(agent_obs_list, dim=-1))

        if not all_parts:
            raise ValueError(
                f"No matching keys found for global obs. "
                f"critic_in_keys: {self.critic_in_keys}, available: {available_keys}"
            )

        global_obs_per_env = torch.cat(all_parts, dim=-1)

        # Repeat for all agents (each agent sees same global obs)
        if len(batch_shape) == 1:
            return global_obs_per_env.repeat(num_agents, 1)
        else:
            return global_obs_per_env.repeat(num_agents, 1, 1)

    def _build_mappo_critic(self):
        """Build centralized MAPPO critic with per-agent value output."""
        _critic = MAPPOCritic(self.num_agents, self.num_reward_groups)
        return Seq(
            Mod(_critic, ["_global_critic_input", "_agent_index"], ["state_value"])
        ).to(self.device)

    def _build_agent_index(self, tensordict: TensorDict) -> torch.Tensor:
        """Build agent index for B1 format: [0,0,...,0, 1,1,...,1]."""
        N = self.num_physical_envs
        batch_shape = tensordict.batch_size
        # Each agent block of N rows gets its agent index
        agent_index = torch.arange(self.num_agents, device=self.device).repeat_interleave(N)
        if len(batch_shape) > 1:
            # [num_envs] → [num_envs, T]
            agent_index = agent_index.unsqueeze(-1).expand(-1, batch_shape[1])
        return agent_index

    def _init_shared_networks(self, observation_spec: CompositeSpec):
        """Initialize shared networks (original behavior)."""
        cfg = self.cfg

        # Build single instances of each network
        self.encoder_priv = self._build_encoder_priv()
        self.adapt_module = self._build_adapt_module()

        # Build actors
        actor_in_keys = [CMD_KEY, OBS_KEY, PRIV_FEATURE_KEY]
        self.actor = self._build_actor(actor_in_keys, with_residual=self.use_residual_module)

        actor_adapt_in_keys = [CMD_KEY, OBS_KEY, PRIV_PRED_KEY]
        self.actor_adapt = self._build_actor(actor_adapt_in_keys, with_residual=self.use_residual_module and cfg.student_with_residual)

        # Build critic
        self._critic_module = self._build_mappo_critic()

        # Build value_norm
        self.value_norm = self.value_norm_cls(input_shape=self.num_reward_groups).to(self.device)

        # Initialize with fake input
        fake_input = observation_spec.zero()

        # MAPPO: build fake global obs + agent_index for LazyLinear init
        fake_input["_global_critic_input"] = self._build_global_obs(fake_input)
        fake_input["_agent_index"] = self._build_agent_index(fake_input)

        self.encoder_priv(fake_input)
        self.actor(fake_input)
        self._critic_module(fake_input)
        self.adapt_module(fake_input)
        self.actor_adapt(fake_input)

        # Initialize weights
        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
        self.apply(init_)

        # Build adapt_ema
        self.adapt_ema = copy.deepcopy(self.adapt_module).requires_grad_(False)

        # Build optimizers
        self.lr_policy = cfg.lr
        if self.cfg.phase == "train":
            policy_params = [
                {"params": self.actor.parameters()},
                {"params": self.encoder_priv.parameters()},
            ]
        else:
            policy_params = [
                {"params": self.actor_adapt.parameters()},
            ]

        self.opt_policy = torch.optim.Adam(policy_params, lr=self.lr_policy)
        self.opt_critic = torch.optim.Adam([{"params": self._critic_module.parameters()}], lr=cfg.lr)
        self.opt_adapt = torch.optim.Adam([{"params": self.adapt_module.parameters()}], lr=cfg.lr)

        if cfg.phase == "train" and cfg.enable_residual_distillation:
            self.opt_adapt_actor = torch.optim.Adam([{"params": self.actor_adapt.parameters()}], lr=cfg.lr)

    def _init_independent_networks(self, observation_spec: CompositeSpec):
        """Initialize independent networks for each agent."""
        cfg = self.cfg
        num_agents = self.num_agents

        # Build network lists using nn.ModuleList
        self.encoder_privs = nn.ModuleList([self._build_encoder_priv() for _ in range(num_agents)])
        self.adapt_modules = nn.ModuleList([self._build_adapt_module() for _ in range(num_agents)])

        # Build actors
        actor_in_keys = [CMD_KEY, OBS_KEY, PRIV_FEATURE_KEY]
        self.actors = nn.ModuleList([
            self._build_actor(actor_in_keys, with_residual=self.use_residual_module)
            for _ in range(num_agents)
        ])

        actor_adapt_in_keys = [CMD_KEY, OBS_KEY, PRIV_PRED_KEY]
        self.actor_adapts = nn.ModuleList([
            self._build_actor(actor_adapt_in_keys, with_residual=self.use_residual_module and cfg.student_with_residual)
            for _ in range(num_agents)
        ])

        # Build critic
        # MAPPO: 1 shared critic regardless of independent_networks
        self._critic_module = self._build_mappo_critic()
        self.value_norm = self.value_norm_cls(input_shape=self.num_reward_groups).to(self.device)

        # Initialize with fake input for each agent
        # Note: fake_input has shape [num_envs, ...] = [num_physical_envs * num_agents, ...]
        # We need per-agent fake input with shape [num_physical_envs, ...]
        full_fake_input = observation_spec.zero()
        N = self.num_physical_envs

        # MAPPO: build fake global obs for LazyLinear init
        fake_global_obs = self._build_global_obs(full_fake_input)

        for i in range(num_agents):
            fake_input = full_fake_input[i * N : (i + 1) * N].clone()

            fake_input["_global_critic_input"] = fake_global_obs[i * N : (i + 1) * N]
            fake_input["_agent_index"] = torch.full((N,), i, device=self.device, dtype=torch.long)

            self.encoder_privs[i](fake_input)
            self.actors[i](fake_input)
            self.adapt_modules[i](fake_input)
            self.actor_adapts[i](fake_input)

        # MAPPO: init shared critic with full fake input
        full_fake_input["_global_critic_input"] = fake_global_obs
        full_fake_input["_agent_index"] = self._build_agent_index(full_fake_input)
        self._critic_module(full_fake_input)

        # Initialize weights
        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
            if isinstance(module, nn.Conv2d):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.)
        self.apply(init_)

        # Build adapt_emas
        self.adapt_emas = nn.ModuleList([
            copy.deepcopy(self.adapt_modules[i]).requires_grad_(False)
            for i in range(num_agents)
        ])

        # Build optimizers - one per agent (critic shared for MAPPO)
        self.lr_policies = [cfg.lr for _ in range(num_agents)]

        self.opt_policies = []
        self.opt_adapts = []
        self.opt_adapt_actors = []

        # MAPPO: single shared critic optimizer
        self.opt_critic = torch.optim.Adam([{"params": self._critic_module.parameters()}], lr=cfg.lr)

        for i in range(num_agents):
            if self.cfg.phase == "train":
                policy_params = [
                    {"params": self.actors[i].parameters()},
                    {"params": self.encoder_privs[i].parameters()},
                ]
            else:
                policy_params = [
                    {"params": self.actor_adapts[i].parameters()},
                ]

            self.opt_policies.append(torch.optim.Adam(policy_params, lr=self.lr_policies[i]))
            self.opt_adapts.append(torch.optim.Adam([{"params": self.adapt_modules[i].parameters()}], lr=cfg.lr))

            if cfg.phase == "train" and cfg.enable_residual_distillation:
                self.opt_adapt_actors.append(torch.optim.Adam([{"params": self.actor_adapts[i].parameters()}], lr=cfg.lr))

    def make_tensordict_primer(self):
        # No recurrent state to prime (adapt_module is an MLP); kept so the env transform list is unchanged.
        primers = {}
        return TensorDictPrimer(primers, reset_key="done")

    def critic(self, tensordict: TensorDict) -> TensorDict:
        """
        Compute state values using the critic network.

        MAPPO: uses shared centralized critic with per-agent output
        (same critic for both shared and independent actor modes).
        """
        return self._critic_mappo(tensordict)

    def _critic_mappo(self, tensordict: TensorDict) -> TensorDict:
        """MAPPO centralized critic (used for both shared and independent actor modes)."""
        has_obs_keys = any(key in tensordict.keys() for key in self.critic_in_keys)
        if has_obs_keys:
            tensordict["_global_critic_input"] = self._build_global_obs(tensordict)
            tensordict["_agent_index"] = self._build_agent_index(tensordict)
        elif "state_value" in tensordict.keys():
            return tensordict
        return self._critic_module(tensordict)

    def get_rollout_policy(self, mode: str="train"):
        # Determine output keys (same for shared and independent modes)
        out_keys = ["sample_log_prob", "action"] + self.dist_keys
        if self.cfg.phase == "finetune":
            out_keys.append(PRIV_PRED_KEY)

        if self.use_independent_networks:
            return self._get_independent_rollout_policy(out_keys)
        else:
            return self._get_shared_rollout_policy(out_keys)

    def _get_shared_rollout_policy(self, out_keys: List[str]):
        """Build rollout policy for shared network mode (original behavior)."""
        modules = []

        if self.cfg.phase == "train":
            modules.append(self.encoder_priv)
            modules.append(self.actor)
            modules.append(self.adapt_module)
        elif self.cfg.phase == "finetune":
            modules.append(self.adapt_ema)
            modules.append(self.actor_adapt)

        policy = Seq(*modules, selected_out_keys=out_keys)
        return policy

    def _get_independent_rollout_policy(self, out_keys: List[str]):
        """Build rollout policy for independent networks mode."""
        # Build per-agent policies
        agent_policies = []
        for i in range(self.num_agents):
            modules = []

            if self.cfg.phase == "train":
                modules.append(self.encoder_privs[i])
                modules.append(self.actors[i])
                modules.append(self.adapt_modules[i])
            elif self.cfg.phase == "finetune":
                modules.append(self.adapt_emas[i])
                modules.append(self.actor_adapts[i])

            agent_policy = Seq(*modules, selected_out_keys=out_keys)
            agent_policies.append(agent_policy)

        # Wrap with MultiAgentRolloutPolicy
        return MultiAgentRolloutPolicy(
            agent_policies=agent_policies,
            num_physical_envs=self.num_physical_envs,
            num_agents=self.num_agents,
            out_keys=out_keys,
        )
    
    def train_op(self, tensordict: TensorDict):
        tensordict = tensordict.exclude("stats")
        info = {}
        if self.cfg.phase == "train":
            info.update(self.train_policy(tensordict.copy()))
            info.update(self.train_adapt(tensordict.copy()))
        elif self.cfg.phase == "finetune":
            info.update(self.train_policy(tensordict.copy()))
            info.update(self.train_adapt(tensordict.copy()))

        self.num_updates += 1

        # Log actor_std for each agent (or single shared actor)
        if self.use_independent_networks:
            for agent_idx in range(self.num_agents):
                actor = self.actors[agent_idx] if self.cfg.phase == "train" else self.actor_adapts[agent_idx]
                action_std = actor.module[0][2].module.actor_std.detach()
                prefix = f"agent{agent_idx}/"
                for joint_name, std in zip(self.joint_names, action_std):
                    info[f"{prefix}actor_std/{joint_name}"] = std
                info[f"{prefix}actor_std/mean"] = action_std.mean()
        else:
            actor = self.actor if self.cfg.phase == "train" else self.actor_adapt
            action_std = actor.module[0][2].module.actor_std.detach()
            for joint_name, std in zip(self.joint_names, action_std):
                info[f"actor_std/{joint_name}"] = std
            info["actor_std/mean"] = action_std.mean()
        return info
    
    def train_policy(self, tensordict: TensorDict):
        if self.use_independent_networks:
            return self._train_policy_independent(tensordict)
        else:
            return self._train_policy_shared(tensordict)

    def _train_policy_shared(self, tensordict: TensorDict):
        """Train policy for shared network mode."""
        infos = []

        # MAPPO: build global obs + agent_index before shuffle (requires B1 format)
        tensordict["_global_critic_input"] = self._build_global_obs(tensordict)
        tensordict["_agent_index"] = self._build_agent_index(tensordict)

        self._compute_advantage(tensordict, self._critic_module, "adv", "ret", update_value_norm=True)

        # entropy coef schedule
        current_iter = self.env.current_iter
        entropy_progress = float(np.clip(current_iter / self.cfg.entropy_decay_iters, 0., 1.))
        self.entropy_coef = self.cfg.entropy_coef_start + (self.cfg.entropy_coef_end - self.cfg.entropy_coef_start) * entropy_progress

        for epoch in range(self.cfg.ppo_epochs):
            batch = make_batch(tensordict, self.cfg.num_minibatches)
            for minibatch in batch:
                info = {}
                info.update(self._update_ppo(minibatch))
                infos.append(info)

                if self.desired_kl is not None: # adaptive learning rate
                    kl = infos[-1]["actor/kl"]
                    if kl > self.desired_kl * 2.0:
                        self.lr_policy = max(1e-5, self.lr_policy / 1.5)
                    elif kl < self.desired_kl / 2.0 and kl > 0.0:
                        self.lr_policy = min(1e-2, self.lr_policy * 1.5)

                for param_group in self.opt_policy.param_groups:
                    param_group["lr"] = self.lr_policy


        infos = pytree.tree_map(lambda *xs: sum(xs).item() / len(xs), *infos)
        infos["actor/lr"] = self.lr_policy
        infos["actor/entropy_coef"] = self.entropy_coef

        ret = tensordict["ret"]
        ret_mean = ret.mean(dim=(0, 1))
        ret_std = ret.std(dim=(0, 1))
        for i, group_name in enumerate(self.reward_groups):
            infos[f"critic/{group_name}.ret_mean"] = ret_mean[i].item()
            infos[f"critic/{group_name}.ret_std"] = ret_std[i].item()
            infos[f"critic/{group_name}.neg_rew_ratio"] = (tensordict[REWARD_KEY][:, :, i] <= 0.).float().mean().item()
        return dict(sorted(infos.items()))

    def _train_policy_independent(self, tensordict: TensorDict):
        """
        Train policy for independent networks mode.

        Key differences from shared mode:
        1. Advantage is computed on full B1 data (shared MAPPO critic + value_norm), then split by agent
        2. Each agent's data is batched and trained separately
        3. Adaptive LR is per-agent
        """
        N = self.num_physical_envs
        num_agents = self.num_agents

        # entropy coef schedule (shared across agents)
        current_iter = self.env.current_iter
        entropy_progress = float(np.clip(current_iter / self.cfg.entropy_decay_iters, 0., 1.))
        self.entropy_coef = self.cfg.entropy_coef_start + (self.cfg.entropy_coef_end - self.cfg.entropy_coef_start) * entropy_progress

        # MAPPO: build global obs + agent_index before split (requires all agents' data)
        tensordict["_global_critic_input"] = self._build_global_obs(tensordict)
        tensordict["_agent_index"] = self._build_agent_index(tensordict)

        # Compute advantage on full B1 data with shared critic + value_norm
        self._compute_advantage(
            tensordict, self._critic_module, "adv", "ret",
            update_value_norm=True, value_norm=self.value_norm
        )

        # Split AFTER advantage computation
        agent_tds = []
        for agent_idx in range(num_agents):
            agent_td = tensordict[agent_idx * N : (agent_idx + 1) * N].clone()
            agent_tds.append(agent_td)

        # Train each agent independently
        # Store infos per agent separately, then aggregate within each agent
        per_agent_infos = [[] for _ in range(num_agents)]  # per_agent_infos[agent_idx] = list of info dicts
        final_infos = {}  # Final aggregated infos with agent prefixes

        for agent_idx in range(num_agents):
            agent_td = agent_tds[agent_idx]

            for epoch in range(self.cfg.ppo_epochs):
                # Make batch for this agent's data
                batch = make_batch(agent_td, self.cfg.num_minibatches)
                for minibatch_idx, minibatch in enumerate(batch):
                    info, kl = self._update_ppo_agent(
                        minibatch,
                        agent_idx,
                        encoder_priv=self.encoder_privs[agent_idx],
                        # teacher stage trains the teacher actor, student stage the student actor (as in shared mode)
                        actor=self.actors[agent_idx] if self.cfg.phase == "train" else self.actor_adapts[agent_idx],
                        critic=self._critic_module,
                        opt_policy=self.opt_policies[agent_idx],
                        opt_critic=self.opt_critic,
                    )
                    per_agent_infos[agent_idx].append(info)

                    # Adaptive learning rate per agent
                    if self.desired_kl is not None:
                        if kl > self.desired_kl * 2.0:
                            self.lr_policies[agent_idx] = max(1e-5, self.lr_policies[agent_idx] / 1.5)
                        elif kl < self.desired_kl / 2.0 and kl > 0.0:
                            self.lr_policies[agent_idx] = min(1e-2, self.lr_policies[agent_idx] * 1.5)

                    for param_group in self.opt_policies[agent_idx].param_groups:
                        param_group["lr"] = self.lr_policies[agent_idx]

            # Aggregate this agent's infos (all have same structure within an agent)
            agent_aggregated = pytree.tree_map(
                lambda *xs: sum(xs).item() / len(xs) if len(xs) > 0 else 0.,
                *per_agent_infos[agent_idx]
            )

            # Add agent prefix to keys and store in final_infos
            prefix = f"agent{agent_idx}/"
            for key, value in agent_aggregated.items():
                final_infos[f"{prefix}{key}"] = value

            # Log per-agent return stats
            ret = agent_td["ret"]
            ret_mean = ret.mean(dim=(0, 1))
            ret_std = ret.std(dim=(0, 1))
            for i, group_name in enumerate(self.reward_groups):
                final_infos[f"{prefix}critic/{group_name}.ret_mean"] = ret_mean[i].item()
                final_infos[f"{prefix}critic/{group_name}.ret_std"] = ret_std[i].item()
                final_infos[f"{prefix}critic/{group_name}.neg_rew_ratio"] = (agent_td[REWARD_KEY][:, :, i] <= 0.).float().mean().item()
            final_infos[f"{prefix}actor/lr"] = self.lr_policies[agent_idx]

        final_infos["actor/entropy_coef"] = self.entropy_coef
        return dict(sorted(final_infos.items()))
    
    @set_recurrent_mode(True)
    def train_adapt(self, tensordict: TensorDict):
        if self.use_independent_networks:
            return self._train_adapt_independent(tensordict)
        else:
            return self._train_adapt_shared(tensordict)

    @set_recurrent_mode(True)
    def _train_adapt_shared(self, tensordict: TensorDict):
        """Original train_adapt for shared network mode."""
        infos = []

        with torch.no_grad():
            self.encoder_priv(tensordict)

        for epoch in range(2):
            for minibatch in make_batch(tensordict, self.cfg.num_minibatches, self.cfg.train_every):
                # --- Adapt module training ---
                self.adapt_module(minibatch)
                priv_loss = self.adapt_loss_fn(minibatch[PRIV_PRED_KEY], minibatch[PRIV_FEATURE_KEY])
                priv_loss = (priv_loss * (~minibatch["is_init"])).mean()
                self.opt_adapt.zero_grad()
                priv_loss.backward()
                _sanitize_grads(self.adapt_module.parameters())
                opt_adapt_grad_norm = nn.utils.clip_grad_norm_(self.adapt_module.parameters(), self.cfg.max_grad_norm)
                self.opt_adapt.step()
                info = {}
                info["adapt/priv_loss"] = priv_loss
                info["adapt/grad_norm"] = opt_adapt_grad_norm
                info["adapt/priv_feature_norm"] = minibatch[PRIV_FEATURE_KEY].norm(p=2, dim=-1).mean()
                info["adapt/priv_pred_norm"] = minibatch[PRIV_PRED_KEY].norm(p=2, dim=-1).mean()

                if self.cfg.phase == "train" and self.cfg.enable_residual_distillation:
                    # residual action distillation
                    with torch.no_grad():
                        dist_teacher = self.actor.get_dist(minibatch)

                    if self.cfg.distill_with_priv_pred:
                        minibatch[PRIV_PRED_KEY] = minibatch[PRIV_PRED_KEY].detach()
                    else:
                        minibatch[PRIV_PRED_KEY] = minibatch[PRIV_FEATURE_KEY].detach()
                    dist_student = self.actor_adapt.get_dist(minibatch)

                    adapt_loss = (dist_teacher.mean - dist_student.mean).square().mean()

                    self.opt_adapt_actor.zero_grad()
                    adapt_loss.backward()
                    _sanitize_grads(self.actor_adapt.parameters())
                    self.opt_adapt_actor.step()
                    info["adapt/adapt_loss"] = adapt_loss

                infos.append(TensorDict(info, []))

        soft_copy_(self.adapt_module, self.adapt_ema, 0.04)

        infos = {k: v.mean().item() for k, v in sorted(torch.stack(infos).items())}
        return infos

    @set_recurrent_mode(True)
    def _train_adapt_independent(self, tensordict: TensorDict):
        """
        Train adapt for independent networks mode.

        Key differences:
        1. Split data by agent FIRST
        2. Each agent trains its own adapt_module independently
        3. Each agent has its own residual distillation (if enabled)
        """
        N = self.num_physical_envs
        num_agents = self.num_agents

        # Split tensordict by agent FIRST
        agent_tds = []
        for agent_idx in range(num_agents):
            agent_td = tensordict[agent_idx * N : (agent_idx + 1) * N].clone()
            agent_tds.append(agent_td)

        # Compute priv_feature for each agent
        with torch.no_grad():
            for agent_idx in range(num_agents):
                self.encoder_privs[agent_idx](agent_tds[agent_idx])

        # Store infos per agent separately, then aggregate within each agent
        per_agent_infos = [[] for _ in range(num_agents)]
        final_infos = {}

        for agent_idx in range(num_agents):
            agent_td = agent_tds[agent_idx]

            for epoch in range(2):
                for minibatch in make_batch(agent_td, self.cfg.num_minibatches, self.cfg.train_every):
                    # --- Adapt module training ---
                    self.adapt_modules[agent_idx](minibatch)
                    priv_loss = self.adapt_loss_fn(minibatch[PRIV_PRED_KEY], minibatch[PRIV_FEATURE_KEY])
                    priv_loss = (priv_loss * (~minibatch["is_init"])).mean()
                    self.opt_adapts[agent_idx].zero_grad()
                    priv_loss.backward()
                    _sanitize_grads(self.adapt_modules[agent_idx].parameters())
                    opt_adapt_grad_norm = nn.utils.clip_grad_norm_(
                        self.adapt_modules[agent_idx].parameters(), self.cfg.max_grad_norm
                    )
                    self.opt_adapts[agent_idx].step()

                    # Info WITHOUT agent prefix (prefix added during aggregation)
                    info = {}
                    info["adapt/priv_loss"] = priv_loss
                    info["adapt/grad_norm"] = opt_adapt_grad_norm
                    info["adapt/priv_feature_norm"] = minibatch[PRIV_FEATURE_KEY].norm(p=2, dim=-1).mean()
                    info["adapt/priv_pred_norm"] = minibatch[PRIV_PRED_KEY].norm(p=2, dim=-1).mean()

                    if self.cfg.phase == "train" and self.cfg.enable_residual_distillation:
                        # residual action distillation per agent
                        with torch.no_grad():
                            dist_teacher = self.actors[agent_idx].get_dist(minibatch)

                        if self.cfg.distill_with_priv_pred:
                            minibatch[PRIV_PRED_KEY] = minibatch[PRIV_PRED_KEY].detach()
                        else:
                            minibatch[PRIV_PRED_KEY] = minibatch[PRIV_FEATURE_KEY].detach()
                        dist_student = self.actor_adapts[agent_idx].get_dist(minibatch)

                        adapt_loss = (dist_teacher.mean - dist_student.mean).square().mean()

                        self.opt_adapt_actors[agent_idx].zero_grad()
                        adapt_loss.backward()
                        _sanitize_grads(self.actor_adapts[agent_idx].parameters())
                        self.opt_adapt_actors[agent_idx].step()
                        info["adapt/adapt_loss"] = adapt_loss

                    per_agent_infos[agent_idx].append(TensorDict(info, []))

            # Update adapt_ema for each agent
            soft_copy_(self.adapt_modules[agent_idx], self.adapt_emas[agent_idx], 0.04)

            # Aggregate this agent's infos and add prefix
            if per_agent_infos[agent_idx]:
                agent_aggregated = {k: v.mean().item() for k, v in sorted(torch.stack(per_agent_infos[agent_idx]).items())}
                prefix = f"agent{agent_idx}/"
                for key, value in agent_aggregated.items():
                    final_infos[f"{prefix}{key}"] = value

        return final_infos
    
    @torch.no_grad()
    def _compute_advantage(
        self,
        tensordict: TensorDict,
        critic: Mod,
        adv_key: str="adv",
        ret_key: str="ret",
        update_value_norm: bool=True,
        value_norm=None,  # Allow passing custom value_norm for independent networks
    ):
        # Use provided value_norm or default to self.value_norm
        if value_norm is None:
            value_norm = self.value_norm

        keys = tensordict.keys(True, True)
        if not ("state_value" in keys and ("next", "state_value") in keys):
            # MAPPO: build global obs + agent_index before flattening to preserve B1 structure
            if "_global_critic_input" not in tensordict.keys():
                tensordict["_global_critic_input"] = self._build_global_obs(tensordict)
                tensordict["_agent_index"] = self._build_agent_index(tensordict)
            # Copy to "next" sub-dict (next obs not available, reuse current)
            tensordict["next", "_global_critic_input"] = tensordict["_global_critic_input"]
            tensordict["next", "_agent_index"] = tensordict["_agent_index"]
            with tensordict.view(-1) as tensordict_flat:
                critic(tensordict_flat)
                critic(tensordict_flat["next"])

        values = tensordict["state_value"]
        next_values = tensordict["next", "state_value"]

        rewards = tensordict[REWARD_KEY]
        if self.cfg.clip_neg_reward:
            rewards = rewards.clamp_min(0.)
        discount = tensordict["next", "discount"]
        terms = tensordict[TERM_KEY]
        dones = tensordict[DONE_KEY]
        values = value_norm.denormalize(values)
        next_values = value_norm.denormalize(next_values)

        adv, ret = self.gae(rewards, terms, dones, values, next_values, discount)

        # Compute and normalize the advantages
        # [num_steps, num_envs, num_reward_groups]
        if self.cfg.normalize_before_sum: # normalize, scale, sum
            adv_norm = (adv - adv.mean(dim=(0, 1))) / (adv.std(dim=(0, 1)) + 0.01)
            adv_norm *= self.reward_scales
            # [num_steps, num_envs, num_reward_groups]
            adv_norm_sum = adv_norm.sum(dim=2, keepdim=True)
            # [num_steps, num_envs, 1]
            adv_final = adv_norm_sum
        else: # scale, sum, normalize
            adv *= self.reward_scales
            adv_sum = adv.sum(dim=2, keepdim=True)
            # [num_steps, num_envs, 1]
            adv_sum_norm = (adv_sum - adv_sum.mean(dim=(0, 1))) / (adv_sum.std(dim=(0, 1)) + 1e-8)
            # [num_steps, num_envs, 1]
            adv_final = adv_sum_norm

        if update_value_norm:
            value_norm.update(ret)
        ret = value_norm.normalize(ret)

        tensordict.set(adv_key, adv_final)
        # shape: (N, T, 1)
        tensordict.set(ret_key, ret)
        tensordict["adv_before_norm"] = adv
        # shape: (N, T, num_reward_groups)
        return tensordict

    # @torch.compile
    def _update_ppo(self, tensordict: TensorDict):
        dist_kwargs_old = tensordict.select(*self.dist_keys)

        if self.cfg.phase == "train":
            self.encoder_priv(tensordict)
            actor = self.actor
        elif self.cfg.phase == "finetune":
            actor = self.actor_adapt
        else:
            raise ValueError(f"Invalid phase: {self.cfg.phase}")

        dist: D.Independent = actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[ACTION_KEY])
        entropy = dist.entropy().mean()

        if self.cfg.phase == "train":
            valid = (tensordict["step_count"] > 1)
        else:
            valid = (tensordict["step_count"] > 5)
        valid = valid.squeeze(-1)

        adv = tensordict["adv"]
        log_ratio = (log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        ratio = torch.exp(log_ratio)
        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1.-self.clip_param, 1.+self.clip_param)
        if self.cfg.normalize_ratio:
            clamped_ratio = ratio.clamp(1.-self.clip_param, 1.+self.clip_param).detach()
            surr1 = surr1 / clamped_ratio
            surr2 = surr2 / clamped_ratio
        policy_loss = - (torch.min(surr1, surr2)[valid]).mean()
        entropy_loss = - self.entropy_coef * entropy

        b_returns = tensordict["ret"]
        values = self._critic_module(tensordict)["state_value"]
        value_loss = self.critic_loss_fn(b_returns, values)
        value_loss = value_loss[valid].mean(dim=0)

        loss = policy_loss + entropy_loss + value_loss.mean()

        self.opt_policy.zero_grad()
        self.opt_critic.zero_grad()
        loss.backward()
        _sanitize_grads(actor.parameters())
        actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm)
        _sanitize_grads(self._critic_module.parameters())
        critic_grad_norm = nn.utils.clip_grad_norm_(self._critic_module.parameters(), self.cfg.max_grad_norm)
        if self.cfg.phase == "train":
            _sanitize_grads(self.encoder_priv.parameters())
            priv_grad_norm = nn.utils.clip_grad_norm_(self.encoder_priv.parameters(), self.cfg.max_grad_norm)
        else:
            priv_grad_norm = torch.zeros(1)
        self.opt_policy.step()
        self.opt_critic.step()

        with torch.no_grad():
            explained_var = 1 - value_loss / b_returns[valid].var(dim=0)
            clipfrac = ((ratio - 1.0).abs() > self.clip_param).float().mean()
            # loc, scale = dist.loc, dist.scale
            # kl = torch.sum(
            #     torch.log(scale) - torch.log(scale_old)
            #     + (torch.square(scale_old) + torch.square(loc_old - loc)) / (2.0 * torch.square(scale))
            #     - 0.5,
            #     dim=-1,
            # ).mean()
            dist_old = self.dist_cls(**dist_kwargs_old)
            kl = D.kl_divergence(dist_old, dist).mean()

        info = {
            "actor/policy_loss": policy_loss.detach(),
            "actor/entropy": entropy.detach(),
            "actor/mean_std": tensordict["scale"].detach().mean(),
            "actor/grad_norm": actor_grad_norm,
            "actor/clamp_ratio": clipfrac,
            "actor/kl": kl,
            "actor/priv_grad_norm": priv_grad_norm,
            'actor/approx_kl': ((ratio - 1) - log_ratio).mean(),
            "critic/grad_norm": critic_grad_norm,
        }
        for i, group_name in enumerate(self.reward_groups):
            info[f"critic/{group_name}.explained_var"] = explained_var[i]
            info[f"critic/{group_name}.value_loss"] = value_loss[i].detach()
        return info

    def _update_ppo_agent(
        self,
        tensordict: TensorDict,
        agent_idx: int,
        encoder_priv: Mod,
        actor: Mod,
        critic: Mod,
        opt_policy: torch.optim.Optimizer,
        opt_critic: torch.optim.Optimizer,
    ):
        """
        PPO update for a single agent (used in independent networks mode).

        Args:
            tensordict: Minibatch data for this agent (already sliced)
            agent_idx: Agent index (for logging)
            encoder_priv: Agent's encoder_priv module
            actor: Agent's actor module
            critic: Agent's critic module
            opt_policy: Agent's policy optimizer
            opt_critic: Agent's critic optimizer
        """
        dist_kwargs_old = tensordict.select(*self.dist_keys)

        if self.cfg.phase == "train":
            encoder_priv(tensordict)
        elif self.cfg.phase != "finetune":
            raise ValueError(f"Invalid phase: {self.cfg.phase}")

        dist: D.Independent = actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[ACTION_KEY])
        entropy = dist.entropy().mean()

        if self.cfg.phase == "train":
            valid = (tensordict["step_count"] > 1)
        else:
            valid = (tensordict["step_count"] > 5)
        valid = valid.squeeze(-1)

        adv = tensordict["adv"]
        log_ratio = (log_probs - tensordict["sample_log_prob"]).unsqueeze(-1)
        ratio = torch.exp(log_ratio)
        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1.-self.clip_param, 1.+self.clip_param)
        if self.cfg.normalize_ratio:
            clamped_ratio = ratio.clamp(1.-self.clip_param, 1.+self.clip_param).detach()
            surr1 = surr1 / clamped_ratio
            surr2 = surr2 / clamped_ratio
        policy_loss = - (torch.min(surr1, surr2)[valid]).mean()
        entropy_loss = - self.entropy_coef * entropy

        b_returns = tensordict["ret"]
        values = critic(tensordict)["state_value"]
        value_loss = self.critic_loss_fn(b_returns, values)
        value_loss = value_loss[valid].mean(dim=0)

        loss = policy_loss + entropy_loss + value_loss.mean()

        opt_policy.zero_grad()
        opt_critic.zero_grad()
        loss.backward()
        _sanitize_grads(actor.parameters())
        actor_grad_norm = nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.max_grad_norm)
        _sanitize_grads(critic.parameters())
        critic_grad_norm = nn.utils.clip_grad_norm_(critic.parameters(), self.cfg.max_grad_norm)
        if self.cfg.phase == "train":
            _sanitize_grads(encoder_priv.parameters())
            priv_grad_norm = nn.utils.clip_grad_norm_(encoder_priv.parameters(), self.cfg.max_grad_norm)
        else:
            priv_grad_norm = torch.zeros(1)
        opt_policy.step()
        opt_critic.step()

        with torch.no_grad():
            explained_var = 1 - value_loss / b_returns[valid].var(dim=0)
            clipfrac = ((ratio - 1.0).abs() > self.clip_param).float().mean()
            dist_old = self.dist_cls(**dist_kwargs_old)
            kl = D.kl_divergence(dist_old, dist).mean()

        # Return info WITHOUT agent prefix (prefix will be added during aggregation)
        info = {
            "actor/policy_loss": policy_loss.detach(),
            "actor/entropy": entropy.detach(),
            "actor/mean_std": tensordict["scale"].detach().mean(),
            "actor/grad_norm": actor_grad_norm,
            "actor/clamp_ratio": clipfrac,
            "actor/kl": kl,
            "actor/priv_grad_norm": priv_grad_norm,
            "actor/approx_kl": ((ratio - 1) - log_ratio).mean(),
            "critic/grad_norm": critic_grad_norm,
        }
        for i, group_name in enumerate(self.reward_groups):
            info[f"critic/{group_name}.explained_var"] = explained_var[i]
            info[f"critic/{group_name}.value_loss"] = value_loss[i].detach()
        return info, kl

    def state_dict(self):
        if self.use_independent_networks:
            return self._state_dict_independent()
        else:
            return self._state_dict_shared()

    def _state_dict_shared(self):
        """Original state_dict for shared network mode."""
        if self.cfg.phase == "train":
            if not self.cfg.enable_residual_distillation:
                hard_copy_(self.actor, self.actor_adapt)
            else:
                actor_std = self.actor.module[0][2].module.actor_std
                actor_adapt_std = self.actor_adapt.module[0][2].module.actor_std
                actor_adapt_std.data.copy_(actor_std.data)

        if self.cfg.phase == "train":
            hard_copy_(self.adapt_module, self.adapt_ema)

        state_dict = OrderedDict()
        for name, module in self.named_children():
            # Save '_critic_module' as 'critic' for backward compatibility with old code
            save_name = "critic" if name == "_critic_module" else name
            state_dict[save_name] = module.state_dict()
        state_dict["last_phase"] = self.cfg.phase
        state_dict["last_iter"] = self.env.current_iter
        state_dict["lr_policy"] = self.lr_policy
        state_dict["mappo_type"] = self.cfg.mappo_type
        return state_dict

    def _state_dict_independent(self):
        """State_dict for independent networks mode."""
        # Copy actor to actor_adapt for each agent
        if self.cfg.phase == "train":
            for i in range(self.num_agents):
                if not self.cfg.enable_residual_distillation:
                    hard_copy_(self.actors[i], self.actor_adapts[i])
                else:
                    actor_std = self.actors[i].module[0][2].module.actor_std
                    actor_adapt_std = self.actor_adapts[i].module[0][2].module.actor_std
                    actor_adapt_std.data.copy_(actor_std.data)

        # Copy adapt_module to adapt_ema for each agent
        if self.cfg.phase == "train":
            for i in range(self.num_agents):
                hard_copy_(self.adapt_modules[i], self.adapt_emas[i])

        state_dict = OrderedDict()
        for name, module in self.named_children():
            state_dict[name] = module.state_dict()
        state_dict["last_phase"] = self.cfg.phase
        state_dict["last_iter"] = self.env.current_iter
        state_dict["lr_policies"] = self.lr_policies  # List of LRs for each agent
        state_dict["independent_networks"] = True
        state_dict["num_agents"] = self.num_agents
        state_dict["mappo_type"] = self.cfg.mappo_type
        return state_dict

    def load_state_dict(self, state_dict, strict=True):
        succeed_keys = []
        failed_keys = []
        for name, module in self.named_children():
            # Handle backward compatibility: old checkpoints have 'critic' but new code uses '_critic_module'
            if name == "_critic_module" and "critic" in state_dict and "_critic_module" not in state_dict:
                _state_dict = state_dict.get("critic", {})
            else:
                _state_dict = state_dict.get(name, {})

            try:
                module.load_state_dict(_state_dict, strict=strict)
                succeed_keys.append(name)
            except Exception as e:
                warnings.warn(f"Failed to load state dict for {name}: {str(e)}")
                failed_keys.append(name)
        print(f"Successfully loaded {succeed_keys}.")

        self.env.set_progress(state_dict.get("last_iter", 0))

        # Handle learning rate loading
        if self.use_independent_networks:
            lr_policies = state_dict.get("lr_policies", None)
            if lr_policies is not None:
                self.lr_policies = lr_policies
                for i, lr in enumerate(self.lr_policies):
                    for param_group in self.opt_policies[i].param_groups:
                        param_group["lr"] = lr
        else:
            lr_policy = state_dict.get("lr_policy", None)
            if lr_policy is not None:
                self.lr_policy = lr_policy
                for param_group in self.opt_policy.param_groups:
                    param_group["lr"] = self.lr_policy

        return failed_keys
