import time
import numpy as np
from typing import Dict, Type
import sched
from types import SimpleNamespace

from termcolor import colored
from loguru import logger

import zmq

import sys
sys.path.append(".")
from utils.strings import resolve_matching_names_values
from utils.common import PORTS
from rl_policy.utils.state_processor import StateProcessor
from rl_policy.utils.command_sender import CommandSender
from rl_policy.utils.onnx_module import Timer

# Import observation classes
from observations import Observation, ObsGroup


class BasePolicy:
    def __init__(
        self,
        robot_config,
        policy_config,
        model_path,
        rl_rate=50,
    ):
        # Initialize key_pressed set here so command_lin_vel_b/ang_vel_b work in
        # multi-agent mode (no local keyboard listener). Overwritten later if listener starts.
        self.key_pressed = set()

        # initialize robot related processes
        robot_type = robot_config["ROBOT_TYPE"]
        self.agent_idx = policy_config.get("agent_idx", None)
        self.state_processor = StateProcessor(
            robot_config, policy_config["isaac_joint_names"],
            agent_idx=self.agent_idx,
        )
        self.command_sender = CommandSender(
            robot_config, policy_config,
            agent_idx=self.agent_idx,
        )
        self.rl_dt = 1.0 / rl_rate

        self.policy_config = policy_config

        self.setup_policy(model_path)
        self.obs_cfg = policy_config["observation"]

        # For multi-agent: patch observation configs
        if self.agent_idx is not None:
            agent_prefix = f"robot_{self.agent_idx}_"
            per_agent_motion_path = policy_config.get("motion_path", None)
            for group_name, obs_items in self.obs_cfg.items():
                if not isinstance(obs_items, dict):
                    continue
                for obs_name, obs_config in obs_items.items():
                    if not isinstance(obs_config, dict):
                        continue
                    # Prefix root_body_name for object observations only.
                    # Motion observations (which have motion_path) use root_body_name
                    # to index into motion data body names — those must stay unprefixed.
                    if "root_body_name" in obs_config and "motion_path" not in obs_config:
                        original = obs_config["root_body_name"]
                        obs_config["root_body_name"] = f"{agent_prefix}{original}"
                    # Use per-agent motion path instead of root path
                    if "motion_path" in obs_config and per_agent_motion_path:
                        obs_config["motion_path"] = per_agent_motion_path

        self.isaac_joint_names = policy_config["isaac_joint_names"]
        self.num_dofs = len(self.isaac_joint_names)

        default_joint_pos_dict = policy_config["default_joint_pos"]
        joint_indices, joint_names, default_joint_pos = resolve_matching_names_values(
            default_joint_pos_dict,
            self.isaac_joint_names,
            preserve_order=True,
            strict=False,
        )
        self.default_dof_angles = np.zeros(len(self.isaac_joint_names))
        self.default_dof_angles[joint_indices] = default_joint_pos

        self.policy_joint_names = policy_config["policy_joint_names"]
        self.num_actions = len(self.policy_joint_names)
        self.controlled_joint_indices = [
            self.isaac_joint_names.index(name)
            for name in self.policy_joint_names
        ]

        action_scale_cfg = policy_config["action_scale"]
        self.action_scale = np.ones((self.num_actions))
        if isinstance(action_scale_cfg, float):
            self.action_scale *= action_scale_cfg
        elif isinstance(action_scale_cfg, dict):
            joint_ids, joint_names, action_scales = resolve_matching_names_values(
                action_scale_cfg, self.policy_joint_names, preserve_order=True
            )
            self.action_scale[joint_ids] = action_scales
        else:
            raise ValueError(f"Invalid action scale type: {type(action_scale_cfg)}")

        # Keypress control state
        self.use_policy_action = False

        self.first_time_init = True
        self.init_count = 0
        self.get_ready_state = False

        # Joint limits
        joint_indices, joint_names, joint_pos_lower_limit = (
            resolve_matching_names_values(
                robot_config["joint_pos_lower_limit"],
                self.isaac_joint_names,
                preserve_order=True,
                strict=False,
            )
        )
        self.joint_pos_lower_limit = np.zeros(self.num_dofs)
        self.joint_pos_lower_limit[joint_indices] = joint_pos_lower_limit

        joint_indices, joint_names, joint_pos_upper_limit = (
            resolve_matching_names_values(
                robot_config["joint_pos_upper_limit"],
                self.isaac_joint_names,
                preserve_order=True,
                strict=False,
            )
        )
        self.joint_pos_upper_limit = np.zeros(self.num_dofs)
        self.joint_pos_upper_limit[joint_indices] = joint_pos_upper_limit

        # joint_indices, joint_names, joint_vel_limit = resolve_matching_names_values(
        #     self.config["joint_vel_limit"], self.robot.isaac_joint_names, preserve_order=True, strict=False
        # )
        # self.joint_vel_limit = np.zeros(self.num_dofs)
        # self.joint_vel_limit[joint_indices] = joint_vel_limit

        # joint_indices, joint_names, joint_effort_limit = resolve_matching_names_values(
        #     self.config["joint_effort_limit"], self.robot.isaac_joint_names, preserve_order=True, strict=False
        # )
        # self.joint_effort_limit = np.zeros(self.num_dofs)
        # self.joint_effort_limit[joint_indices] = joint_effort_limit

        # Input: ZMQ control channel (multi-agent) or local keyboard/joystick
        if self.agent_idx is not None:
            # Multi-agent: subscribe to shared control channel
            import threading
            self.use_joystick = False
            zmq_ctrl = zmq.Context.instance()
            self.control_cmd_sub = zmq_ctrl.socket(zmq.SUB)
            self.control_cmd_sub.setsockopt(zmq.SUBSCRIBE, b"")
            self.control_cmd_sub.setsockopt(zmq.CONFLATE, 0)
            self.control_cmd_sub.setsockopt(zmq.RCVTIMEO, 0)
            self.control_cmd_sub.connect(f"tcp://127.0.0.1:{PORTS['control_cmd']}")
            print(f"Agent {self.agent_idx}: subscribed to control channel (port {PORTS['control_cmd']})")
        elif robot_config.get("USE_JOYSTICK", False):
            print("Using joystick")
            self.use_joystick = True
            self.control_cmd_sub = None
            self.wc_msg = None
            if robot_type == "g1_real":
                self.last_wc_msg = self.robot.read_wireless_controller()
            else:
                from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
                from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

                if robot_config.get("INTERFACE", None):
                    ChannelFactoryInitialize(robot_config["DOMAIN_ID"], robot_config["INTERFACE"])
                else:
                    ChannelFactoryInitialize(robot_config["DOMAIN_ID"])

                self.wireless_controller_sub = ChannelSubscriber(
                    "rt/wirelesscontroller", WirelessController_
                )
                self.wireless_controller_sub.Init(None, 0)
                self.last_wc_msg = SimpleNamespace(
                    A=False, B=False, X=False, Y=False,
                    L1=False, L2=False, R1=False, R2=False,
                )
            print("Wireless Controller Initialized")
        else:
            import threading
            print("Using keyboard")
            self.use_joystick = False
            self.control_cmd_sub = None
            self.key_listener_thread = threading.Thread(
                target=self.start_key_listener, daemon=True
            )
            self.key_listener_thread.start()

        # ZMQ publisher for gantry commands (only primary agent or single-agent)
        if self.agent_idx is None or self.agent_idx == 0:
            zmq_ctx = zmq.Context.instance()
            self.gantry_cmd_pub = zmq_ctx.socket(zmq.PUB)
            self.gantry_cmd_pub.setsockopt(zmq.SNDHWM, 1)
            self.gantry_cmd_pub.setsockopt(zmq.LINGER, 0)
            self.gantry_cmd_pub.bind(f"tcp://*:{PORTS['gantry_cmd']}")
        else:
            self.gantry_cmd_pub = None

        # Setup observations after state processor is initialized
        self.setup_observations()

    def setup_policy(self, model_path):
        # load onnx policy
        from rl_policy.utils.onnx_module import ONNXModule
        onnx_module = ONNXModule(model_path)

        # Auto-initialize missing inputs (e.g. hidden states like cvae_hx)
        in_keys = onnx_module.in_keys
        in_shapes = onnx_module.meta["in_shapes"][0]
        self._policy_init_states = {}
        for key, shape in zip(in_keys, in_shapes):
            if isinstance(key, str) and key not in ("command", "policy", "object", "is_init"):
                self._policy_init_states[key] = np.zeros(shape, dtype=np.float32)

        def policy(input_dict):
            for key, init_val in self._policy_init_states.items():
                if key not in input_dict:
                    input_dict[key] = init_val

            output_dict = onnx_module(input_dict)
            action = output_dict["action"].squeeze(0)
            next_state_dict = {k[1]: v for k, v in output_dict.items() if k[0] == "next"}
            input_dict.update(next_state_dict)

            q_target = self.default_dof_angles.copy()
            q_target[self.controlled_joint_indices] += \
                action * self.action_scale

            return action, q_target, input_dict

        self.policy = policy

    def setup_observations(self):
        """Setup observations for policy inference"""
        self.observations: Dict[str, ObsGroup] = {}
        self.reset_callbacks = []
        self.update_callbacks = []
        
        # Create observation instances based on config
        for obs_group, obs_items in self.obs_cfg.items():
            print(f"obs_group: {obs_group}")
            obs_funcs = {}
            for obs_name, obs_config in obs_items.items():
                print(f"\t{obs_name}: {obs_config}")
                # Skip null/empty obs configs (e.g. depth_camera: null from HDMI export)
                if obs_config is None:
                    continue
                if obs_name not in Observation.registry:
                    print(f"\t[skip] {obs_name}: not registered in Observation registry")
                    continue
                obs_class: Type[Observation] = Observation.registry[obs_name]
                obs_func = obs_class(env=self, **obs_config)
                obs_funcs[obs_name] = obs_func
                self.reset_callbacks.append(obs_func.reset)
                self.update_callbacks.append(obs_func.update)
            self.observations[obs_group] = ObsGroup(obs_group, obs_funcs)

    def reset(self):
        self.state_dict["paused"] = False
        for reset_callback in self.reset_callbacks:
            reset_callback()

    def update(self):
        for update_callback in self.update_callbacks:
            update_callback(self.state_dict)

    def prepare_obs_for_rl(self):
        """Prepare observation for policy inference using observation classes"""
        obs_dict: Dict[str, np.ndarray] = {}
        for obs_group in self.observations.values():
            obs = obs_group.compute()
            obs_dict[obs_group.name] = obs[None, :].astype(np.float32)
        return obs_dict

    def get_init_target(self):
        if self.init_count > 500:
            self.init_count = 500

        # interpolate from current dof_pos to default angles
        dof_pos = self.state_processor.joint_pos
        progress = self.init_count / 500
        q_target = dof_pos + (self.default_dof_angles - dof_pos) * progress
        self.init_count += 1
        return q_target

    @property
    def command(self):
        return np.zeros(0)

    def start_key_listener(self):
        """Start a key listener using pynput."""

        self.key_pressed = set()
        def on_press(keycode):
            try:
                if keycode not in self.key_pressed:
                    self.key_pressed.add(keycode)
                    self.handle_keyboard_button(keycode)
            except AttributeError as e:
                logger.warning(
                    f"Keyboard key {keycode}. Error: {e}")
                pass  # Handle special keys if needed
        
        def on_release(keycode):
            try:
                if keycode in self.key_pressed:
                    self.key_pressed.remove(keycode)
            except AttributeError as e:
                logger.warning(
                    f"Keyboard key {keycode}. Error: {e}")
                pass

        from sshkeyboard import listen_keyboard
        listener = listen_keyboard(on_press=on_press, on_release=on_release)
        listener.start()
        listener.join()  # Keep the thread alive

    def handle_keyboard_button(self, keycode):
        """
        Rule:
        ]: Use policy actions
        o: Set actions to zero
        i: Set to init state
        5: Increase kp (coarse)
        6: Decrease kp (coarse)
        4: Decrease kp (fine)
        7: Increase kp (fine)
        0: Reset kp
        """
        from rl_policy.utils import skill_sequencer
        if skill_sequencer.handle_key(keycode):                 # w/a/s/d/q/e/r/f -> skill library (if loaded)
            return
        if keycode == "]":
            self.reset()
            self.use_policy_action = True
            self.get_ready_state = False
            logger.info("Using policy actions")
            self.phase = 0.0
            # Notify simulator to disable gantry
            if self.gantry_cmd_pub is not None:
                self.gantry_cmd_pub.send(b"disable", flags=zmq.DONTWAIT)
        elif keycode == "o":
            self.use_policy_action = False
            self.get_ready_state = False
            logger.info("Actions set to zero")
        elif keycode == "i":
            self.use_policy_action = False
            self.get_ready_state = True
            self.init_count = 0
            logger.info("Setting to init state")
        elif keycode == "c":
            # Reset button: stop all policies, re-enable gantry (safe hold)
            self.use_policy_action = False
            self.get_ready_state = False
            if self.gantry_cmd_pub is not None:
                self.gantry_cmd_pub.send(b"enable", flags=zmq.DONTWAIT)
            logger.info("Reset: policies stopped, gantry re-enabled")
        elif keycode == "5":
            self.command_sender.kp_level -= 0.01
        elif keycode == "6":
            self.command_sender.kp_level += 0.01
        elif keycode == "4":
            self.command_sender.kp_level -= 0.1
        elif keycode == "7":
            self.command_sender.kp_level += 0.1
        elif keycode == "0":
            self.command_sender.kp_level = 1.0

        if keycode in ["5", "6", "4", "7", "0"]:
            logger.info(
                colored(f"Debug kp level: {self.command_sender.kp_level}", "green")
            )

    def process_joystick_input(self):
        """Poll current wireless controller state and translate to high-level key events."""
        try:
            raw_msg = self.wireless_controller_sub.Read()
        except Exception:
            return
        if raw_msg is None:
            return
        self.wc_msg = self._decode_wireless_controller(raw_msg)

        if self.wc_msg is None:
            return

        # print(f"wc_msg.A: {self.wc_msg.A}")
        if self.wc_msg.A and not self.last_wc_msg.A:
            self.handle_joystick_button("A")
        if self.wc_msg.B and not self.last_wc_msg.B:
            self.handle_joystick_button("B")
        if self.wc_msg.X and not self.last_wc_msg.X:
            self.handle_joystick_button("X")
        if self.wc_msg.Y and not self.last_wc_msg.Y:
            self.handle_joystick_button("Y")
        if self.wc_msg.L1 and not self.last_wc_msg.L1:
            self.handle_joystick_button("L1")
        if self.wc_msg.L2 and not self.last_wc_msg.L2:
            self.handle_joystick_button("L2")
        if self.wc_msg.R1 and not self.last_wc_msg.R1:
            self.handle_joystick_button("R1")
        if self.wc_msg.R2 and not self.last_wc_msg.R2:
            self.handle_joystick_button("R2")
        
        self.last_wc_msg = self.wc_msg
    
    def _decode_wireless_controller(self, msg):
        key_bits = {
            "R1": 0,
            "L1": 1,
            "R2": 4,
            "L2": 5,
            "A": 8,
            "B": 9,
            "X": 10,
            "Y": 11,
        }
        keys = getattr(msg, "keys", 0)
        return SimpleNamespace(
            A=bool(keys & (1 << key_bits["A"])),
            B=bool(keys & (1 << key_bits["B"])),
            X=bool(keys & (1 << key_bits["X"])),
            Y=bool(keys & (1 << key_bits["Y"])),
            L1=bool(keys & (1 << key_bits["L1"])),
            L2=bool(keys & (1 << key_bits["L2"])),
            R1=bool(keys & (1 << key_bits["R1"])),
            R2=bool(keys & (1 << key_bits["R2"])),
        )
    
    def handle_joystick_button(self, cur_key):
        if cur_key == "R1":
            self.use_policy_action = True
            self.get_ready_state = False
            self.reset()
            logger.info(colored("Using policy actions", "blue"))
            self.phase = 0.0  # type: ignore
        elif cur_key == "R2":
            self.use_policy_action = False
            self.get_ready_state = False
            logger.info(colored("Actions set to zero", "blue"))
        elif cur_key == "A":
            self.get_ready_state = True
            self.init_count = 0
            logger.info(colored("Setting to init state", "blue"))
        # elif cur_key == "Y+left":
        #     self.command_sender.kp_level -= 0.1
        # elif cur_key == "Y+right":
        #     self.command_sender.kp_level += 0.1
        # elif cur_key == "A+left":
        #     self.command_sender.kp_level -= 0.01
        # elif cur_key == "A+right":
        #     self.command_sender.kp_level += 0.01

        # Debug print for kp level tuning
        if cur_key in ["Y+left", "Y+right", "A+left", "A+right"]:
            logger.info(colored(f"Debug kp level: {self.command_sender.kp_level}", "green"))

    def run(self):
        total_inference_cnt = 0
        
        state_dict = {}
        state_dict["action"] = np.zeros(self.num_actions)
        self.state_dict = state_dict
        self.total_inference_cnt = total_inference_cnt
        self.perf_dict = {}

        try:
            scheduler = sched.scheduler(time.perf_counter, time.sleep)
            next_run_time = time.perf_counter()
            
            while True:
                scheduler.enterabs(next_run_time, 1, self._rl_step_scheduled, ())
                scheduler.run()
                
                next_run_time += self.rl_dt
                self.total_inference_cnt += 1

                if self.total_inference_cnt % 100 == 0:
                    print(f"total_inference_cnt: {self.total_inference_cnt}")
                    for key, value in self.perf_dict.items():
                        print(f"\t{key}: {value/100*1000:.3f} ms")
                    self.perf_dict = {}
        except KeyboardInterrupt:
            pass

    def _poll_control_cmd(self):
        """Poll shared control channel for key commands (multi-agent mode)."""
        if self.control_cmd_sub is None:
            return
        while True:
            try:
                msg = self.control_cmd_sub.recv_string(flags=zmq.DONTWAIT)
                self.handle_keyboard_button(msg)
            except zmq.Again:
                break

    def _rl_step_scheduled(self):
        loop_start = time.perf_counter()

        with Timer(self.perf_dict, "prepare_low_state"):
            self._poll_control_cmd()
            if self.use_joystick:
                self.process_joystick_input()

            if not self.state_processor._prepare_low_state():
                print("low state not ready.")
                return
            
        try:
            with Timer(self.perf_dict, "prepare_obs"):
                # Prepare observations
                self.update()
                obs_dict = self.prepare_obs_for_rl()
                self.state_dict.update(obs_dict)
                self.state_dict["is_init"] = np.zeros(1, dtype=bool)

            with Timer(self.perf_dict, "policy"):
                # Inference
                action, q_target, self.state_dict = self.policy(self.state_dict)
                action = action.clip(-100, 100)
                self.state_dict["action"] = action
                self.state_dict["q_target"] = q_target
        except Exception as e:
            print(f"Error in policy inference: {e}")
            self.state_dict["action"] = np.zeros(self.num_actions)
            return

        with Timer(self.perf_dict, "rule_based_control_flow"):
            # rule based control flow
            if self.get_ready_state:
                q_target = self.get_init_target()
            elif self.use_policy_action:
                q_target = self.state_dict["q_target"]
            else:
                q_target = self.state_processor.joint_pos

            # # Clip q target
            # q_target = np.clip(
            #     q_target, self.joint_pos_lower_limit, self.joint_pos_upper_limit
            # )

            # Send command
            cmd_q = q_target
            cmd_dq = np.zeros(self.num_dofs)
            cmd_tau = np.zeros(self.num_dofs)
            self.command_sender.send_command(cmd_q, cmd_dq, cmd_tau)

        elapsed = time.perf_counter() - loop_start
        if elapsed > self.rl_dt:
            logger.warning(f"RL step took {elapsed:.6f} seconds, expected {self.rl_dt} seconds")

if __name__ == "__main__":
    import argparse
    import yaml
    parser = argparse.ArgumentParser(description="Robot")
    parser.add_argument(
        "--robot_config", type=str, default="config/robot/g1.yaml", help="robot config file"
    )
    parser.add_argument(
        "--policy_config", type=str, help="policy config file"
    )
    args = parser.parse_args()

    with open(args.policy_config) as file:
        policy_config = yaml.load(file, Loader=yaml.FullLoader)
    with open(args.robot_config) as file:
        robot_config = yaml.load(file, Loader=yaml.FullLoader)
    model_path = args.policy_config.replace(".yaml", ".onnx")

    policy = BasePolicy(
        robot_config=robot_config,
        policy_config=policy_config,
        model_path=model_path,
        rl_rate=50,
    )
    policy.run()
