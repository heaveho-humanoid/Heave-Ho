import numpy as np
import zmq
import threading
import time


from utils.strings import get_joint_names
from loguru import logger
from typing import Dict
from utils.common import ZMQSubscriber, PORTS, LowStateMessage
from utils.depth_shm import DepthShmBuffer

class StateProcessor:
    """Listens to the unitree sdk channels and converts observation into isaac compatible order.
    Assumes the message in the channel follows the joint order of unitree_joint_names.
    """
    def __init__(self, robot_config, dest_joint_names, agent_idx=None):
        self.mocap_ip = robot_config.get("MOCAP_IP", "localhost")

        if agent_idx is not None:
            self.low_state_port = PORTS[f"robot_{agent_idx}_low_state"]
        else:
            self.low_state_port = PORTS["low_state"]
        state_host = robot_config.get("LOW_STATE_HOST", "127.0.0.1")
        state_endpoint = f"tcp://{state_host}:{self.low_state_port}"

        self.zmq_context = zmq.Context.instance()
        self.low_state_socket: zmq.Socket = self.zmq_context.socket(zmq.SUB)
        self.low_state_socket.setsockopt(zmq.SUBSCRIBE, b"")
        self.low_state_socket.setsockopt(zmq.CONFLATE, 1)
        self.low_state_socket.setsockopt(zmq.RCVTIMEO, 10)
        self.low_state_socket.connect(state_endpoint)
        self.latest_low_state: LowStateMessage | None = None

        # Initialize joint mapping
        self.num_dof = len(dest_joint_names)
        source_joint_names = get_joint_names(robot_config["ROBOT_TYPE"])
        self.joint_indices_in_source = [source_joint_names.index(name) for name in dest_joint_names]
        self.joint_names = dest_joint_names

        self.qpos = np.zeros(3 + 4 + self.num_dof)
        self.qvel = np.zeros(3 + 3 + self.num_dof)

        # create views of qpos and qvel
        self.root_pos_w = self.qpos[0:3]
        self.root_lin_vel_w = self.qvel[0:3]

        self.root_quat_b = self.qpos[3:7]
        self.root_ang_vel_b = self.qvel[3:6]

        self.joint_pos = self.qpos[7:]
        self.joint_vel = self.qvel[6:]

        self.mocap_subscribers: Dict[str, ZMQSubscriber] = {}  # Dictionary to store ZMQ subscribers
        self.mocap_threads = {}      # Dictionary to store subscriber threads
        self.mocap_data = {}         # Dictionary to store received mocap data
        self.mocap_data_lock = threading.Lock()  # Lock for thread-safe access

        # Depth shared memory (optional)
        self.depth_enable = bool(robot_config.get("DEPTH_ENABLE", False))
        self.depth_h = int(robot_config.get("DEPTH_HEIGHT", 60))
        self.depth_w = int(robot_config.get("DEPTH_WIDTH", 106))
        default_far = float(robot_config.get("DEPTH_DEFAULT_FAR_M", 2.0))
        self.latest_depth_m: np.ndarray = np.full(
            (self.depth_h, self.depth_w), default_far, dtype=np.float32
        )
        self.depth_last_tick = 0
        self._depth_shm: DepthShmBuffer | None = None
        if self.depth_enable:
            base_shm = str(robot_config.get("DEPTH_SHM_NAME", "onboard_depth"))
            # Per-agent SHM name matches what sim bridge writes
            if agent_idx is not None:
                shm_name = f"robot_{agent_idx}_{base_shm}"
            else:
                shm_name = base_shm
            self._depth_shm = DepthShmBuffer(
                shm_name, self.depth_h, self.depth_w, create=False
            )
            logger.info(f"Depth SHM reader attached: {shm_name}")

    def _prepare_depth(self) -> None:
        """Refresh latest_depth_m from shared memory (sim writer or real capture thread)."""
        if not self.depth_enable or self._depth_shm is None:
            return
        got = self._depth_shm.read_latest_copy()
        if got is not None:
            arr, tick = got
            self.latest_depth_m = arr
            self.depth_last_tick = tick

    def register_subscriber(self, object_name: str, port: int | None = None):
        if object_name in self.mocap_subscribers:
            return

        # init ZMQ subscriber
        port = PORTS.get(f"{object_name}_pose", port)
        subscriber = ZMQSubscriber(port)
        self.mocap_subscribers[object_name] = subscriber

        def _sub_thread(obj_name: str):
            while True:
                try:
                    pose_msg = self.mocap_subscribers[obj_name].receive_pose()
                    if pose_msg:
                        with self.mocap_data_lock:
                            self.mocap_data[f"{obj_name}_pos"] = pose_msg.position
                            self.mocap_data[f"{obj_name}_quat"] = pose_msg.quaternion
                except zmq.Again:
                    time.sleep(0.001)
                except Exception as e:
                    logger.warning(f"{obj_name} subscriber error: {e}")
                    time.sleep(0.01)

        # start subscriber thread
        th = threading.Thread(target=_sub_thread, args=(object_name,), daemon=True)
        th.start()
        self.mocap_threads[object_name] = th


    def get_mocap_data(self, key: str):
        """Thread-safe method to get mocap data"""
        with self.mocap_data_lock:
            return self.mocap_data.get(key, None)

    def _prepare_low_state(self):
        if hasattr(self, "low_state_socket"):
            self._receive_low_state()
            if not self.latest_low_state:
                return False

            low_state = self.latest_low_state
            self.root_quat_b[:] = low_state.quaternion
            self.root_ang_vel_b[:] = low_state.gyroscope

            source_joint_pos = low_state.joint_positions
            source_joint_vel = low_state.joint_velocities
            for dst_idx, src_idx in enumerate(self.joint_indices_in_source):
                self.joint_pos[dst_idx] = source_joint_pos[src_idx]
                self.joint_vel[dst_idx] = source_joint_vel[src_idx]

            self._prepare_depth()
            return True
        elif hasattr(self, "robot"):
            try:
                state = self.robot.read_low_state()
            except Exception as e:
                logger.warning(f"Failed to read G1 low state: {e}")
                return False

            if state is None:
                return False

            # IMU
            self.root_quat_b[:] = state.imu.quat  # [w, x, y, z]
            self.root_ang_vel_b[:] = state.imu.omega

            # Joints
            for dst_idx, src_idx in enumerate(self.joint_indices_in_source):
                self.joint_pos[dst_idx] = state.motor.q[src_idx]
                self.joint_vel[dst_idx] = state.motor.dq[src_idx]
            return True

    def _receive_low_state(self):
        """Fetch the most recent low state message from the ZMQ socket."""
        if not hasattr(self, "low_state_socket"):
            return

        while True:
            try:
                data = self.low_state_socket.recv(flags=zmq.DONTWAIT)
            except zmq.Again:
                break
            try:
                self.latest_low_state = LowStateMessage.from_bytes(data)
            except Exception as exc:
                logger.warning(f"Failed to decode low state message: {exc}")
