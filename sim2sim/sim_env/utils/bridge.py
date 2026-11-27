import numpy as np
import glfw
import mujoco
import zmq

from loguru import logger

import sys
sys.path.append(".")
from utils.strings import resolve_matching_names_values, get_joint_names
from utils.math import quat_mul, quat_conjugate, yaw_quat
from utils.common import LowStateMessage, LowCmdMessage, PORTS
from utils.depth_shm import DepthShmBuffer
from sim_env.utils.depth_publisher_sim import SimDepthShmPublisher


class SimulationBridge:

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        mj_data: mujoco.MjData,
        robot_config: dict,
        scene_config: dict,
        prefix: str = "",
        low_state_port: int | None = None,
        low_cmd_port: int | None = None,
    ):
        self.robot_config = robot_config
        self.scene_config = scene_config
        self.prefix = prefix
        self.robot_joint_names = get_joint_names(robot_config["ROBOT_TYPE"])
        self.mj_model = mj_model
        self.mj_data = mj_data

        self.torques = np.zeros(self.mj_model.nu)

        # ZMQ communication setup
        self.zmq_context = zmq.Context.instance()

        self.low_state_port = (
            low_state_port
            or robot_config.get("LOW_STATE_PORT", PORTS.get("low_state", 5590))
        )
        low_state_bind_addr = robot_config.get("LOW_STATE_BIND_ADDR", "*")
        low_state_endpoint = f"tcp://{low_state_bind_addr}:{self.low_state_port}"
        self.low_state_pub = self.zmq_context.socket(zmq.PUB)
        self.low_state_pub.setsockopt(zmq.SNDHWM, 1)
        self.low_state_pub.setsockopt(zmq.LINGER, 0)
        self.low_state_pub.bind(low_state_endpoint)

        self.low_cmd_port = (
            low_cmd_port
            or robot_config.get("LOW_CMD_PORT", PORTS.get("low_cmd", 5591))
        )
        low_cmd_host = robot_config.get("LOW_CMD_HOST", "127.0.0.1")
        low_cmd_endpoint = f"tcp://{low_cmd_host}:{self.low_cmd_port}"
        self.low_cmd_sub = self.zmq_context.socket(zmq.SUB)
        self.low_cmd_sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.low_cmd_sub.setsockopt(zmq.CONFLATE, 1)
        self.low_cmd_sub.setsockopt(zmq.RCVTIMEO, 0)
        self.low_cmd_sub.setsockopt(zmq.LINGER, 0)
        self.low_cmd_sub.connect(low_cmd_endpoint)

        total_joints = len(self.robot_joint_names)
        self.cmd_q = np.zeros(total_joints, dtype=np.float32)
        self.cmd_dq = np.zeros(total_joints, dtype=np.float32)
        self.cmd_tau = np.zeros(total_joints, dtype=np.float32)
        self.cmd_kp = np.zeros(total_joints, dtype=np.float32)
        self.cmd_kd = np.zeros(total_joints, dtype=np.float32)
        self.has_received_command = False

        self.init_joint_indices()

        # Depth shared memory publisher (optional)
        self._depth_shm_hub: SimDepthShmPublisher | None = None
        if robot_config.get("DEPTH_ENABLE", False):
            dw = int(robot_config.get("DEPTH_WIDTH", 106))
            dh = int(robot_config.get("DEPTH_HEIGHT", 60))
            # Per-agent SHM/camera names derived from prefix (e.g. robot_0_)
            base_shm = str(robot_config.get("DEPTH_SHM_NAME", "onboard_depth"))
            base_cam = robot_config.get("DEPTH_CAMERA_NAME")
            shm_name = f"{prefix}{base_shm}" if prefix else base_shm
            camera_name = (f"{prefix}{base_cam}" if (prefix and base_cam) else base_cam)
            depth_shm = DepthShmBuffer(shm_name, dh, dw, create=True)
            # Build per-bridge robot_config override so renderer uses correct camera
            rc_override = dict(robot_config)
            if camera_name is not None:
                rc_override["DEPTH_CAMERA_NAME"] = camera_name
            self._depth_shm_hub = SimDepthShmPublisher(
                mj_model, rc_override, depth_shm
            )
            logger.info(
                "Depth SHM writer ready name={} camera={} size={}x{}",
                shm_name, camera_name, dw, dh,
            )

    def init_joint_indices(self):
        joint_names_mujoco = [
            self.mj_model.joint(i).name for i in range(self.mj_model.njnt)
        ]
        # Build joint_id -> actuator_id mapping via actuator_trnid
        joint_to_actuator = {}
        for act_idx in range(self.mj_model.nu):
            jnt_id = self.mj_model.actuator_trnid[act_idx, 0]
            joint_to_actuator[jnt_id] = act_idx

        self.joint_indices_robot = []
        self.qpos_adrs = []
        self.qvel_adrs = []
        self.act_adrs = []

        # For multi-robot: strip prefix from MuJoCo names before matching
        for i, mj_name in enumerate(joint_names_mujoco):
            unprefixed = mj_name
            if self.prefix and mj_name.startswith(self.prefix):
                unprefixed = mj_name[len(self.prefix):]
            elif self.prefix:
                continue  # skip joints belonging to other robots

            if unprefixed in self.robot_joint_names:
                print(f"[{self.prefix or 'default'}] matched joint: {mj_name} -> {unprefixed}")
                self.joint_indices_robot.append(self.robot_joint_names.index(unprefixed))
                self.qpos_adrs.append(self.mj_model.jnt_qposadr[i])
                self.qvel_adrs.append(self.mj_model.jnt_dofadr[i])
                self.act_adrs.append(joint_to_actuator[i])

        # Find root free joint from config
        root_joint_name = self.robot_config.get("ROOT_JOINT", "pelvis_root")
        if self.prefix:
            root_joint_name = self.prefix + root_joint_name
        if root_joint_name not in joint_names_mujoco:
            raise ValueError(f"Root joint '{root_joint_name}' not found in MuJoCo model")
        root_joint_idx = joint_names_mujoco.index(root_joint_name)
        self.root_qpos_adr = self.mj_model.jnt_qposadr[root_joint_idx]
        self.root_qvel_adr = self.mj_model.jnt_dofadr[root_joint_idx]

        # Joint effort limits
        if self.prefix:
            unprefixed_joint_names = [
                joint_names_mujoco[i][len(self.prefix):]
                for i in range(self.mj_model.njnt)
                if joint_names_mujoco[i].startswith(self.prefix)
            ]
        else:
            unprefixed_joint_names = joint_names_mujoco

        joint_effort_limit_dict = self.robot_config["joint_effort_limit"]
        _, joint_names_matched, joint_effort_limit = (
            resolve_matching_names_values(
                joint_effort_limit_dict,
                unprefixed_joint_names,
                preserve_order=True,
                strict=False,
            )
        )
        self.joint_effort_limit_mjc = np.array(joint_effort_limit)
        # Map matched names to actuator ctrl indices
        ctrl_indices = []
        for name in joint_names_matched:
            prefixed_name = (self.prefix + name) if self.prefix else name
            jnt_idx = joint_names_mujoco.index(prefixed_name)
            ctrl_indices.append(joint_to_actuator[jnt_idx])
        self.joint_idx_in_ctrl = np.array(ctrl_indices)

    def compute_torques(self):
        self.torques[:] = 0.0
        self._poll_low_cmd()

        if self.has_received_command:
            for robot_idx, qpos_addr, qvel_addr, act_addr in zip(
                self.joint_indices_robot,
                self.qpos_adrs,
                self.qvel_adrs,
                self.act_adrs,
            ):
                q_des = self.cmd_q[robot_idx]
                dq_des = self.cmd_dq[robot_idx]
                tau_ff = self.cmd_tau[robot_idx]
                kp = self.cmd_kp[robot_idx]
                kd = self.cmd_kd[robot_idx]

                self.torques[act_addr] = (
                    tau_ff
                    + kp * (q_des - self.mj_data.qpos[qpos_addr])
                    + kd * (dq_des - self.mj_data.qvel[qvel_addr])
                )
        # Set the torque limit
        self.torques[self.joint_idx_in_ctrl] = np.clip(
            self.torques[self.joint_idx_in_ctrl],
            -self.joint_effort_limit_mjc,
            self.joint_effort_limit_mjc,
        )

    def _poll_low_cmd(self):
        """Non-blocking command subscriber that keeps the most recent message."""
        if self.low_cmd_sub is None:
            return

        updated = False
        while True:
            try:
                data = self.low_cmd_sub.recv(flags=zmq.DONTWAIT)
            except zmq.Again:
                break

            try:
                low_cmd = LowCmdMessage.from_bytes(data)
            except Exception as exc:
                logger.warning(f"Failed to decode low command message: {exc}")
                continue

            if low_cmd.q_target.size != len(self.robot_joint_names):
                logger.warning(
                    "Received low command with unexpected size {}",
                    low_cmd.q_target.size,
                )
                continue

            self.cmd_q[:] = low_cmd.q_target
            self.cmd_dq[:] = low_cmd.dq_target
            self.cmd_tau[:] = low_cmd.tau_ff
            self.cmd_kp[:] = low_cmd.kp
            self.cmd_kd[:] = low_cmd.kd
            updated = True

        if updated:
            self.has_received_command = True

    def publish_low_state(self):
        if self.mj_data == None:
            return

        joint_pos_partial = self.mj_data.qpos[self.qpos_adrs]
        joint_vel_partial = self.mj_data.qvel[self.qvel_adrs]
        joint_torque_partial = self.mj_data.actuator_force[self.act_adrs]

        joint_pos_full = np.zeros(len(self.robot_joint_names), dtype=np.float32)
        joint_vel_full = np.zeros(len(self.robot_joint_names), dtype=np.float32)
        joint_tau_full = np.zeros(len(self.robot_joint_names), dtype=np.float32)
        for mjc_idx, robot_idx in enumerate(self.joint_indices_robot):
            joint_pos_full[robot_idx] = joint_pos_partial[mjc_idx]
            joint_vel_full[robot_idx] = joint_vel_partial[mjc_idx]
            joint_tau_full[robot_idx] = joint_torque_partial[mjc_idx]

        # quaternion: w, x, y, z — FULL orientation incl. yaw, same as the real IMU.
        # (Previously yaw was stripped here; HDMI policies only use it for projected gravity, which is
        #  yaw-invariant, but SONIC needs the robot heading relative to the reference motion.)
        root_quat_b = self.mj_data.qpos[self.root_qpos_adr + 3:self.root_qpos_adr+7]

        # angular velocity: x, y, z
        root_ang_vel_b = self.mj_data.qvel[self.root_qvel_adr + 3:self.root_qvel_adr+6]
        low_state_msg = LowStateMessage(
            quaternion=root_quat_b,
            gyroscope=root_ang_vel_b,
            joint_positions=joint_pos_full,
            joint_velocities=joint_vel_full,
            joint_torques=joint_tau_full,
            tick=int(self.mj_data.time * 1e3),
        )

        try:
            self.low_state_pub.send(low_state_msg.to_bytes(), flags=zmq.DONTWAIT)
        except zmq.Again:
            pass

    def publish_depth(self) -> None:
        if self._depth_shm_hub is None:
            return
        if self.mj_data is None:
            return
        self._depth_shm_hub.publish(self.mj_data)
