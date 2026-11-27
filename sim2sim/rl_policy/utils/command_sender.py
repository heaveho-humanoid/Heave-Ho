import time
import numpy as np
import zmq

from utils.strings import resolve_matching_names_values
from utils.strings import get_joint_names
from utils.common import LowCmdMessage, PORTS


class CommandSender:
    def __init__(self, robot_config, policy_config, agent_idx=None):
        # init robot and kp kd
        self._kp_level = 1.0  # 0.1

        self.policy_config = policy_config
        robot_joint_names = get_joint_names(robot_config["ROBOT_TYPE"])

        joint_kp_dict = self.policy_config["joint_kp"]
        joint_indices, joint_names, joint_kp = resolve_matching_names_values(
            joint_kp_dict,
            robot_joint_names,
            preserve_order=True,
            strict=False,
        )
        self.joint_kp_default = np.zeros(len(robot_joint_names))
        self.joint_kp_default[joint_indices] = joint_kp
        self.joint_kp = self.joint_kp_default.copy()

        joint_kd_dict = self.policy_config["joint_kd"]
        joint_indices, joint_names, joint_kd = resolve_matching_names_values(
            joint_kd_dict,
            robot_joint_names,
            preserve_order=True,
            strict=False,
        )
        self.joint_kd = np.zeros(len(robot_joint_names))
        self.joint_kd[joint_indices] = joint_kd

        default_joint_pos_dict = self.policy_config["default_joint_pos"]
        joint_indices, joint_names, default_joint_pos = resolve_matching_names_values(
            default_joint_pos_dict,
            robot_joint_names,
            preserve_order=True,
            strict=False,
        )
        self.default_joint_pos = np.zeros(len(robot_joint_names))
        self.default_joint_pos[joint_indices] = default_joint_pos

        joint_names_isaac = self.policy_config["isaac_joint_names"]
        self.joint_indices_robot = [robot_joint_names.index(name) for name in joint_names_isaac]
        self.num_robot_joints = len(robot_joint_names)

        # init low cmd publisher
        self.zmq_context = zmq.Context.instance()
        if agent_idx is not None:
            self.low_cmd_port = PORTS[f"robot_{agent_idx}_low_cmd"]
        else:
            self.low_cmd_port = robot_config.get(
                "LOW_CMD_PORT", PORTS.get("low_cmd", 55901)
            )
        bind_addr = robot_config.get("LOW_CMD_BIND_ADDR", "*")
        bind_endpoint = f"tcp://{bind_addr}:{self.low_cmd_port}"

        self.lowcmd_socket: zmq.Socket = self.zmq_context.socket(zmq.PUB)
        self.lowcmd_socket.setsockopt(zmq.SNDHWM, 1)
        self.lowcmd_socket.setsockopt(zmq.LINGER, 0)
        self.lowcmd_socket.bind(bind_endpoint)

        self.InitLowCmd()

    @property
    def kp_level(self):
        return self._kp_level

    @kp_level.setter
    def kp_level(self, value):
        self._kp_level = value
        self.joint_kp[:] = self.joint_kp_default * self._kp_level

    def InitLowCmd(self):
        self.cmd_q = np.zeros(self.num_robot_joints)
        self.cmd_dq = np.zeros(self.num_robot_joints)
        self.cmd_tau = np.zeros(self.num_robot_joints)

        self.cmd_q[:] = self.default_joint_pos

    def send_command(self, cmd_q, cmd_dq, cmd_tau):
        self.cmd_q[self.joint_indices_robot] = cmd_q
        self.cmd_dq[self.joint_indices_robot] = cmd_dq
        self.cmd_tau[self.joint_indices_robot] = cmd_tau

        message = LowCmdMessage(
            q_target=self.cmd_q,
            dq_target=self.cmd_dq,
            tau_ff=self.cmd_tau,
            kp=self.joint_kp,
            kd=self.joint_kd,
        )
        try:
            self.lowcmd_socket.send(message.to_bytes(), flags=zmq.DONTWAIT)
        except zmq.Again:
            pass