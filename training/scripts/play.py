import torch
import hydra
import numpy as np
import einops
import itertools
import os
import datetime
import re
from omegaconf import OmegaConf

from isaaclab.app import AppLauncher

from torchrl.envs.utils import set_exploration_type, ExplorationType
from tensordict.nn import TensorDictSequential

from active_adaptation.utils.export import export_onnx
from active_adaptation.utils.wandb import parse_checkpoint_path


def get_contact_offsets(command_cfg):
    """
    Get contact_target_pos_offset from command config.
    Supports both old format (global) and new format (per-agent).

    Returns:
        For old format: List[List[float]] - [[x,y,z], [x,y,z]] (one per eef)
        For new format: List[List[List[float]]] - [[[x,y,z], [x,y,z]], ...] (per agent, per eef)
    """
    # Check for per-agent config (new format)
    if hasattr(command_cfg, 'agent_0') and command_cfg.agent_0 is not None:
        offsets = []
        agent_idx = 0
        while hasattr(command_cfg, f'agent_{agent_idx}'):
            agent_cfg = getattr(command_cfg, f'agent_{agent_idx}')
            if agent_cfg is not None and hasattr(agent_cfg, 'contact_target_pos_offset'):
                agent_offset = [list(o) for o in agent_cfg.contact_target_pos_offset]
                offsets.append(agent_offset)
            else:
                break
            agent_idx += 1
        return offsets if offsets else None
    # Fallback to global config (old format)
    elif hasattr(command_cfg, 'contact_target_pos_offset'):
        return np.array(command_cfg.contact_target_pos_offset).tolist()
    else:
        return None


@hydra.main(config_path="../cfg", config_name="play", version_base=None)
def main(cfg):
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    
    app_launcher = AppLauncher(cfg.app)
    simulation_app = app_launcher.app

    from helpers import EpisodeStats, make_env_policy, ObsNorm, ObsOODDetector
    env, policy, vecnorm = make_env_policy(cfg)
    
    if cfg.export_policy:
        import time
        import copy
        import yaml

        # Load checkpoint to get wandb info and checkpoint number
        checkpoint_path = parse_checkpoint_path(cfg.checkpoint_path)
        wandb_run_id = "unknown"
        checkpoint_num = "unknown"

        if checkpoint_path is not None:
            state_dict = torch.load(checkpoint_path, weights_only=False)
            # Get wandb run ID from state_dict
            if "wandb" in state_dict and "id" in state_dict["wandb"]:
                wandb_run_id = state_dict["wandb"]["id"]

            # Extract checkpoint number from filename
            filename = os.path.basename(checkpoint_path)
            match = re.search(r'checkpoint_(\d+)', filename)
            if match:
                checkpoint_num = match.group(1)
            elif filename.endswith('_final.pt'):
                checkpoint_num = "final"

        fake_input = env.observation_spec[0].rand().cpu()
        fake_input["is_init"] = torch.tensor(1, dtype=bool)
        fake_input = fake_input.unsqueeze(0)

        def test(m, x):
            start = time.perf_counter()
            for _ in range(1000):
                m(x)
            return (time.perf_counter() - start) / 1000

        FILE_PATH = os.path.dirname(__file__)
        num_agents = getattr(env, "num_agents", 1)

        # Extract per-agent policies
        if hasattr(policy, 'use_independent_networks') and policy.use_independent_networks:
            rollout = policy.get_rollout_policy()
            agent_policies = [copy.deepcopy(p) for p in rollout.agent_policies]
        else:
            shared = policy.get_rollout_policy()
            agent_policies = [copy.deepcopy(shared) for _ in range(num_agents)]

        # Build base policy_config (shared by all agents)
        dict_cfg = OmegaConf.to_container(cfg, resolve=True)

        ## observation
        policy_config = dict()
        obs_cfg = dict()
        for k in agent_policies[0].in_keys:
            if k in dict_cfg["task"]["observation"]:
                obs_cfg[k] = dict_cfg["task"]["observation"][k]
        policy_config["observation"] = obs_cfg

        ## action
        policy_config["action_scale"] = dict_cfg["task"]["action"]["action_scaling"]

        ## joint names and stiffness/damping
        from active_adaptation.assets import get_asset_meta
        asset_meta = get_asset_meta(env.robots[0])
        policy_config["isaac_joint_names"] = asset_meta["joint_names_isaac"]
        joint_kp, joint_kd = {}, {}
        for actuator_name, actuator in asset_meta["actuators"].items():
            stiffness = actuator["stiffness"]
            if isinstance(stiffness, float):
                joint_name_expr = actuator["joint_names_expr"]
                if not isinstance(joint_name_expr, list):
                    joint_name_expr = [joint_name_expr]
                for joint_name in joint_name_expr:
                    joint_kp.update({joint_name: stiffness})
            elif isinstance(stiffness, dict):
                joint_kp.update(stiffness)
            else:
                raise ValueError(f"Unsupported stiffness type: {type(stiffness)}")

            damping = actuator["damping"]
            if isinstance(damping, float):
                joint_name_expr = actuator["joint_names_expr"]
                if not isinstance(joint_name_expr, list):
                    joint_name_expr = [joint_name_expr]
                for joint_name in joint_name_expr:
                    joint_kd.update({joint_name: damping})
            elif isinstance(damping, dict):
                joint_kd.update(damping)
            else:
                raise ValueError(f"Unsupported damping type: {type(damping)}")

        policy_config["joint_kp"] = joint_kp
        policy_config["joint_kd"] = joint_kd
        policy_config["default_joint_pos"] = asset_meta["init_state"]["joint_pos"]

        ## policy joint names
        from active_adaptation.envs.mdp.action import JointPosition
        action_manager: JointPosition = env.action_manager
        policy_config["policy_joint_names"] = action_manager.joint_names

        ## command
        command = env.command_manager
        cmd_key = "command" if "command" in policy_config["observation"] else "command_"
        command_obs = policy_config["observation"][cmd_key]
        for obs_key in [k for k, v in command_obs.items() if v is None]:   # terms disabled with `null` in the task yaml
            del command_obs[obs_key]
        contact_target_pos_offset = None
        from active_adaptation.envs.mdp.commands.hdmi.command import RobotObjectTracking
        command: RobotObjectTracking
        assert command.datasets[0].num_motions == 1
        tracking_keypoint_names = command.tracking_keypoint_names
        tracking_joint_names = command.tracking_joint_names
        motion_duration_second = command.datasets[0].lengths[0].item() * env.step_dt
        future_steps = command.future_steps.tolist()
        root_body_name = command.root_body_name

        # for motion observation
        for obs_key in command_obs:
            command_obs[obs_key]["motion_duration_second"] = motion_duration_second
            command_obs[obs_key]["motion_path"] = cfg.task.command.data_path
            command_obs[obs_key]["future_steps"] = future_steps
            command_obs[obs_key]["body_names"] = tracking_keypoint_names
            command_obs[obs_key]["joint_names"] = tracking_joint_names
            command_obs[obs_key]["root_body_name"] = root_body_name

        object_asset_name = cfg.task.command.object_asset_name
        object_body_name = cfg.task.command.object_body_name
        contact_target_pos_offset = get_contact_offsets(cfg.task.command)
        # for object observation in object obs
        object_obs = policy_config["observation"].get("object", None)
        if object_obs is not None:
            for obs_key in object_obs:
                if obs_key == "ref_contact_pos_b":
                    object_obs[obs_key]["object_name"] = object_body_name
                else:
                    object_obs[obs_key]["object_name"] = object_asset_name
                object_obs[obs_key]["root_body_name"] = root_body_name

        # Export per-agent policies
        export_base = os.path.join(FILE_PATH, "exports", cfg.task.name, f"policy-{wandb_run_id}-{checkpoint_num}")
        for agent_idx, agent_policy in enumerate(agent_policies):
            agent_dir = os.path.join(export_base, f"agent_{agent_idx}")
            os.makedirs(agent_dir, exist_ok=True)

            obs_keys = [k for k in agent_policy.in_keys if k in obs_cfg]
            obs_norm = ObsNorm.from_vecnorm(vecnorm, obs_keys)
            ood_detector = ObsOODDetector(obs_keys, sigma=5.0)
            _policy = TensorDictSequential(obs_norm, ood_detector, agent_policy).cpu()

            print(f"[Agent {agent_idx}] Inference time: {test(_policy, fake_input)}")

            # Save .pt
            pt_path = os.path.join(agent_dir, "policy.pt")
            torch.save(_policy, pt_path)

            # Save .onnx
            meta = {}
            export_onnx(_policy, fake_input, os.path.join(agent_dir, "policy.onnx"), meta)

            # Save per-agent policy_config
            agent_config = copy.deepcopy(policy_config)
            agent_config["agent_idx"] = agent_idx
            agent_config["num_agents"] = num_agents
            agent_config["motion_path"] = f"{cfg.task.command.data_path}/agent_{agent_idx}"

            # Per-agent contact offsets
            if contact_target_pos_offset is not None:
                agent_obj_obs = agent_config["observation"].get("object", None)
                if agent_obj_obs and "ref_contact_pos_b" in agent_obj_obs:
                    if isinstance(contact_target_pos_offset[0][0], list):
                        # per-agent format: pick this agent's offsets
                        agent_obj_obs["ref_contact_pos_b"]["contact_target_pos_offset"] = contact_target_pos_offset[agent_idx]
                    else:
                        # global format: same for all agents
                        agent_obj_obs["ref_contact_pos_b"]["contact_target_pos_offset"] = contact_target_pos_offset

            config_path = os.path.join(agent_dir, "policy_config.yaml")
            with open(config_path, "w") as f:
                yaml.dump(agent_config, f, sort_keys=False)

            print(f"[Agent {agent_idx}] Exported to {agent_dir}")

        print(f"All {num_agents} agent(s) exported to {export_base}")

    stats_keys = [
        k for k in env.reward_spec.keys(True, True) 
        if isinstance(k, tuple) and k[0]=="stats"
    ]
    episode_stats = EpisodeStats(stats_keys, device=env.device)
    rollout_policy = policy.get_rollout_policy("eval")

    env.base_env.eval()
    td_ = env.reset()
    assert not env.base_env.training
    with torch.inference_mode(), set_exploration_type(ExplorationType.MODE):
        torch.compiler.cudagraph_mark_step_begin()
        for i in itertools.count():
            td_ = rollout_policy(td_)
            td, td_ = env.step_and_maybe_reset(td_)
            episode_stats.add(td)

            if len(episode_stats) >= env.num_envs:
                print("Step", i)
                for k, v in sorted(episode_stats.pop().items(True, True)):
                    print(k, torch.mean(v).item())

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()