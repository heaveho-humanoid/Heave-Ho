import mujoco
import mujoco.viewer
import numpy as np
import time
from threading import Thread
import sched
import os

import sys
sys.path.append(".")
import zmq
from sim_env.utils.bridge import SimulationBridge
from sim_env.utils.elastic_band import ElasticBand
from utils.common import PORTS

class BaseSimulator:
    def __init__(self, robot_config, scene_config):
        self.robot_config = robot_config
        self.scene_config = scene_config
        self.sim_dt = self.scene_config["SIMULATE_DT"]
        self.viewer_dt = self.scene_config["VIEWER_DT"]

        self.init_scene()

        # Multi-agent setup
        self.num_agents = self.scene_config.get("num_agents", 1)
        agent_prefixes = self.scene_config.get("agent_prefixes", [""])

        # Per-agent robot configs (optional, falls back to shared robot_config)
        agent_robot_config_paths = self.scene_config.get("agent_robot_configs", None)
        if agent_robot_config_paths:
            import yaml
            self.agent_robot_configs = []
            for path in agent_robot_config_paths:
                with open(path) as f:
                    self.agent_robot_configs.append(yaml.load(f, Loader=yaml.FullLoader))
        else:
            self.agent_robot_configs = [self.robot_config] * self.num_agents

        if self.num_agents > 1:
            self.sim_bridges = []
            for i, prefix in enumerate(agent_prefixes):
                low_state_port = PORTS.get(f"robot_{i}_low_state")
                low_cmd_port = PORTS.get(f"robot_{i}_low_cmd")
                agent_config = self.agent_robot_configs[i]
                bridge = SimulationBridge(
                    self.mj_model, self.mj_data, agent_config, self.scene_config,
                    prefix=prefix,
                    low_state_port=low_state_port,
                    low_cmd_port=low_cmd_port,
                )
                self.sim_bridges.append(bridge)
                print(f"Created bridge for agent {i} (prefix={prefix}, type={agent_config['ROBOT_TYPE']}) "
                      f"low_state={low_state_port} low_cmd={low_cmd_port}")
            self.sim_bridge = self.sim_bridges[0]
        else:
            prefix = agent_prefixes[0] if agent_prefixes[0] else ""
            # If prefix looks like "robot_N_", use per-agent ports
            low_state_port = None
            low_cmd_port = None
            if prefix.startswith("robot_") and prefix.endswith("_"):
                idx = prefix.replace("robot_", "").replace("_", "")
                if idx.isdigit():
                    low_state_port = PORTS.get(f"robot_{idx}_low_state")
                    low_cmd_port = PORTS.get(f"robot_{idx}_low_cmd")
            self.sim_bridge = SimulationBridge(
                self.mj_model, self.mj_data, self.robot_config, self.scene_config,
                prefix=prefix,
                low_state_port=low_state_port,
                low_cmd_port=low_cmd_port,
            )
            self.sim_bridges = [self.sim_bridge]

        # for more scenes
        self.init_subscriber()
        self.init_publisher()

        self.sim_thread = Thread(target=self.SimulationThread)

        try:
            if os.name == 'posix':
                import ctypes
                libc = ctypes.CDLL("libc.so.6")
                SCHED_FIFO = 1
                class sched_param(ctypes.Structure):
                    _fields_ = [("sched_priority", ctypes.c_int)]

                param = sched_param()
                param.sched_priority = 50
                try:
                    libc.sched_setscheduler(0, SCHED_FIFO, ctypes.byref(param))
                    print("Set real-time scheduling priority")
                except:
                    print("Could not set real-time priority (try running with sudo)")
        except:
            pass

    def init_subscriber(self):
        pass

    def init_publisher(self):
        pass

    def init_scene(self):
        robot_scene = self.scene_config["ROBOT_SCENE"]
        self.mj_model = mujoco.MjModel.from_xml_path(robot_scene)
        self.mj_data = mujoco.MjData(self.mj_model)
        self.mj_model.opt.timestep = self.sim_dt

        num_agents = self.scene_config.get("num_agents", 1)
        agent_prefixes = self.scene_config.get("agent_prefixes", [""])

        # Per-agent robot configs (for mixed-robot scenes)
        agent_robot_config_paths = self.scene_config.get("agent_robot_configs", None)
        if agent_robot_config_paths:
            import yaml
            _agent_configs = []
            for path in agent_robot_config_paths:
                with open(path) as f:
                    _agent_configs.append(yaml.load(f, Loader=yaml.FullLoader))
        else:
            _agent_configs = [self.robot_config] * num_agents

        # Enable the elastic band (per robot)
        if self.scene_config["ENABLE_ELASTIC_BAND"]:
            # Compute initial body positions for elastic band targets
            mujoco.mj_forward(self.mj_model, self.mj_data)

            self.elastic_bands = []
            self.band_attached_links = []
            for i, prefix in enumerate(agent_prefixes):
                band = ElasticBand()
                band_body = _agent_configs[i].get("ELASTIC_BAND_BODY", "torso_link")
                body_name = f"{prefix}{band_body}" if prefix else band_body
                link_id = self.mj_model.body(body_name).id
                # Set elastic band target above each robot's initial position
                initial_pos = self.mj_data.xpos[link_id]
                band.point = np.array([initial_pos[0], initial_pos[1], 3.0])
                self.elastic_bands.append(band)
                self.band_attached_links.append(link_id)

            # Single-robot backwards compat
            self.elastic_band = self.elastic_bands[0]
            self.band_attached_link = self.band_attached_links[0]

            def key_callback(keycode):
                for band in self.elastic_bands:
                    band.MujocoKeyCallback(keycode)
        else:
            self.elastic_bands = []
            key_callback = None

        # ZMQ subscriber for gantry commands from policy process
        if self.scene_config["ENABLE_ELASTIC_BAND"]:
            zmq_ctx = zmq.Context.instance()
            self.gantry_cmd_sub = zmq_ctx.socket(zmq.SUB)
            self.gantry_cmd_sub.setsockopt(zmq.SUBSCRIBE, b"")
            self.gantry_cmd_sub.setsockopt(zmq.CONFLATE, 1)
            self.gantry_cmd_sub.setsockopt(zmq.RCVTIMEO, 0)
            self.gantry_cmd_sub.connect(f"tcp://127.0.0.1:{PORTS['gantry_cmd']}")

        self.viewer = mujoco.viewer.launch_passive(
            self.mj_model,
            self.mj_data,
            key_callback=key_callback if self.scene_config["ENABLE_ELASTIC_BAND"] else None,
            show_left_ui=False,
            show_right_ui=False,
        )

        # Camera tracking (use first agent's config)
        track_body = _agent_configs[0].get("TRACK_BODY", "pelvis")
        if agent_prefixes[0]:
            pelvis_name = f"{agent_prefixes[0]}{track_body}"
        else:
            pelvis_name = track_body
        self.pelvis_body_id = self.mj_model.body(pelvis_name).id
        self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.viewer.cam.trackbodyid = self.pelvis_body_id

        # keyboard skill sequencer display (draws only once a policy publishes skill status)
        self.skill_overlay = None
        if self.scene_config.get("num_agents", 1) >= 2:    # init_scene runs before self.num_agents is set
            from sim_env.skill_overlay import SkillOverlay
            self.skill_overlay = SkillOverlay(self.mj_model, self.mj_data, agent_prefixes)
            self.skill_overlay.start(self.viewer)                # own thread, not the physics loop

    def _poll_gantry_cmd(self):
        try:
            msg = self.gantry_cmd_sub.recv(flags=zmq.DONTWAIT)
            # b"disable" -> disable all bands; b"enable" -> re-enable
            # (unknown/empty message defaults to disable for backwards compat)
            if msg == b"enable":
                for band in self.elastic_bands:
                    band.enable = True
                print("Gantry re-enabled by policy")
            else:
                for band in self.elastic_bands:
                    band.enable = False
                print("Gantry disabled by policy")
        except zmq.Again:
            pass

    def sim_step(self):
        for bridge in self.sim_bridges:
            bridge.publish_low_state()
            bridge.publish_depth()
        if self.scene_config["ENABLE_ELASTIC_BAND"]:
            self._poll_gantry_cmd()
            for band, link_id in zip(self.elastic_bands, self.band_attached_links):
                if band.enable:
                    pos = self.mj_data.xpos[link_id]
                    lin_vel = self.mj_data.cvel[link_id, 3:6]
                    self.mj_data.xfrc_applied[link_id, :3] = (
                        band.Advance(pos, lin_vel)
                    )
        # Accumulate torques from all bridges
        ctrl = self.mj_data.ctrl
        ctrl[:] = 0.0
        for bridge in self.sim_bridges:
            bridge.compute_torques()
            ctrl[:] += bridge.torques
        mujoco.mj_step(self.mj_model, self.mj_data)

    def SimulationThread(self):
        sim_cnt = 0
        start_time = time.time()

        scheduler = sched.scheduler(time.perf_counter, time.sleep)
        next_run_time = time.perf_counter()

        while self.viewer.is_running():
            scheduler.enterabs(next_run_time, 1, self._sim_step_scheduled, ())
            scheduler.run()

            next_run_time += self.sim_dt
            sim_cnt += 1

            if sim_cnt % (self.viewer_dt / self.sim_dt) == 0:
                self.viewer.sync()

            # Get FPS
            if sim_cnt % 100 == 0:
                current_time = time.time()
                print(f"FPS: {100 / (current_time - start_time)}")
                start_time = current_time

    def _sim_step_scheduled(self):
        loop_start = time.perf_counter()
        self.sim_step()
        elapsed = time.perf_counter() - loop_start
        if elapsed > self.sim_dt:
            print(f"Sim step took {elapsed:.6f} seconds, expected {self.sim_dt}")


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Robot")
    parser.add_argument(
        "--robot_config", type=str, default="config/robot/g1.yaml", help="robot config file"
    )
    parser.add_argument(
        "--scene_config", type=str, default="config/scene/g1_29dof_nohand.yaml", help="scene config file"
    )
    args = parser.parse_args()

    with open(args.robot_config) as file:
        robot_config = yaml.load(file, Loader=yaml.FullLoader)
    with open(args.scene_config) as file:
        scene_config = yaml.load(file, Loader=yaml.FullLoader)

    simulation = BaseSimulator(robot_config, scene_config)
    simulation.sim_thread.start()
