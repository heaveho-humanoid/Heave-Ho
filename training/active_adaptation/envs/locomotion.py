import os
import json
import torch
from isaaclab.utils import configclass

import active_adaptation
from active_adaptation.envs.base import _Env

class SimpleEnv(_Env):
    def __init__(self, cfg):
        super().__init__(cfg)
        # Note: self.robots is initialized in setup_scene() before command_manager is created
        
        if self.sim.has_gui():
            from isaaclab.envs.ui import BaseEnvWindow, ViewportCameraController
            from isaaclab.envs import ViewerCfg
            # hacks to make IsaacLab happy. we don't use them.
            self.lookat_env_i = (
                self.scene._default_env_origins.cpu() 
                - torch.tensor(self.cfg.viewer.lookat)
            ).norm(dim=-1).argmin().item()
            self.cfg.viewer.env_index = self.lookat_env_i
            self.manager_visualizers = {}
            self.window = BaseEnvWindow(self, window_name="IsaacLab")
            self.viewport_camera_controller = ViewportCameraController(
                self,
                ViewerCfg(self.cfg.viewer.eye, self.cfg.viewer.lookat, origin_type="env")
            )

            look_at_env_id = self.lookat_env_i
            self.sim.set_camera_view(
                eye=self.scene.env_origins[look_at_env_id].cpu() + torch.as_tensor(self.cfg.viewer.eye),
                target=self.scene.env_origins[look_at_env_id].cpu() + torch.as_tensor(self.cfg.viewer.lookat)
            )

        self.action_buf: torch.Tensor = self.action_manager.action_buf
        self.last_action: torch.Tensor = self.action_manager.applied_action

    def setup_scene(self):
        import active_adaptation.envs.scene as scene

        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.assets import AssetBaseCfg, ArticulationCfg
        from isaaclab.sensors import ContactSensorCfg
        from active_adaptation.assets import ROBOTS, OBJECTS, get_asset_meta
        from active_adaptation.envs.terrain import TERRAINS
        
        env_spacing = self.cfg.viewer.get("env_spacing", 2.0)
        scene_cfg = InteractiveSceneCfg(num_envs=self.cfg.num_envs, env_spacing=env_spacing, replicate_physics=False)
        scene_cfg.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(intensity=750.0),
        )

        # Create multiple robots: robot_0, robot_1, ...
        num_agents = self.cfg.get("num_agents", 1)
        robot_type = self.cfg.robot.get("robot_type", self.cfg.robot.name)
        for agent_idx in range(num_agents):
            import copy
            robot_cfg: ArticulationCfg = copy.deepcopy(ROBOTS[self.cfg.robot.name])

            if hasattr(self.cfg.robot, 'override_params'):
                from active_adaptation.utils import update_class_from_dict
                update_class_from_dict(robot_cfg, self.cfg.robot.override_params, _ns="")

            robot_cfg.prim_path = f"{{ENV_REGEX_NS}}/Robot_{agent_idx}"
            if hasattr(robot_cfg.spawn, 'usd_path'):
                robot_cfg.spawn.usd_path = robot_cfg.spawn.usd_path.format(ROBOT_TYPE=robot_type)
            elif hasattr(robot_cfg.spawn, 'asset_path'):
                robot_cfg.spawn.asset_path = robot_cfg.spawn.asset_path.format(ROBOT_TYPE=robot_type)
            setattr(scene_cfg, f"robot_{agent_idx}", robot_cfg)

        # command.object_scale replaces the base scale of the object asset (suitcase.usd is a 0.2 x 0.3 x 0.4 m box);
        # randomization.body_scale then picks a box size per env on top of it.
        if "object_asset_name" in self.cfg.command:
            obj_name = self.cfg.command.object_asset_name
            obj_contact_body_name = self.cfg.command.object_body_name

            obj_cfg = OBJECTS[obj_name]
            obj_cfg.prim_path = "{ENV_REGEX_NS}/" + obj_name
            obj_type = self.cfg.command.get("object_type", obj_name)
            obj_cfg.spawn.usd_path = obj_cfg.spawn.usd_path.format(OBJECT_TYPE=obj_type)
            if "object_scale" in self.cfg.command:
                obj_cfg.spawn.scale = tuple(self.cfg.command.object_scale)
                print(f"[Info] Overriding main object '{obj_name}' base scale to {obj_cfg.spawn.scale}")
            print(f"Using object type {obj_type} with asset {obj_cfg.spawn.usd_path}")
            setattr(scene_cfg, obj_name, obj_cfg)

            # add contact sensor to the box for each robot
            eef_names = self.cfg.command.get("contact_eef_body_name", [])
            contact_geom_prim_path = "{ENV_REGEX_NS}/" + obj_name + "/" + obj_contact_body_name

            for agent_idx in range(num_agents):
                for eef_name in eef_names:
                    contact_sensor_name = f"robot_{agent_idx}_{eef_name}_{obj_name}_contact_forces"
                    eef_prim_path = f"{{ENV_REGEX_NS}}/Robot_{agent_idx}/" + eef_name
                    setattr(scene_cfg, contact_sensor_name, ContactSensorCfg(
                        prim_path=eef_prim_path,
                        history_length=0,
                        track_air_time=False,
                        filter_prim_paths_expr=[contact_geom_prim_path],
                    ))
                
        body_scale_rand = self.cfg.randomization.get("body_scale", None)
        if body_scale_rand is not None:
            from active_adaptation.assets.spawn import clone
            asset = getattr(scene_cfg, body_scale_rand.name)
            spawn_func = asset.spawn.func.__wrapped__
            asset.spawn.func = clone(spawn_func)
            asset.spawn.scale_range = tuple(body_scale_rand.scale_range)
            asset.spawn.homogeneous_scale = body_scale_rand.get("homogeneous_scale", False)
            # optional discrete sizes: one of scale_choices per env (absolute), jittered by scale_range
            scale_choices = body_scale_rand.get("scale_choices", None)
            if scale_choices is not None:
                fixed = body_scale_rand.get("fixed_choice", None)
                asset.spawn.scale_choices = [list(c) for c in scale_choices]
                asset.spawn.scale_choice_fixed = fixed
                asset.spawn.scale = tuple(scale_choices[0 if fixed is None else int(fixed)])
            print(f"Randomized {body_scale_rand.name} scale to {asset.spawn.scale_range}")

        scene_cfg.terrain = TERRAINS[self.cfg.terrain]
        # Create contact force sensors for each robot
        for agent_idx in range(num_agents):
            contact_sensor_name = f"contact_forces_{agent_idx}"
            contact_body_pattern = self.cfg.get("contact_body_pattern", ".*(ankle_roll|wrist_.*)_link")
            setattr(scene_cfg, contact_sensor_name, ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot_{agent_idx}/{contact_body_pattern}",
                history_length=3,
                track_air_time=True
            ))

        
        sim_cfg = sim_utils.SimulationCfg(
            dt=self.cfg.sim.isaac_physics_dt,
            render=sim_utils.RenderCfg(rendering_mode="quality"),
            device=f"cuda:{active_adaptation.get_local_rank()}"
        )
        
        sim_cfg.physx.gpu_max_rigid_patch_count = 2**21
        sim_cfg.physx.gpu_found_lost_pairs_capacity = 2538320 # 2**20
        sim_cfg.physx.gpu_found_lost_aggregate_pairs_capacity = 2**26
        sim_cfg.physx.gpu_total_aggregate_pairs_capacity = 2**24
        sim_cfg.physx.enable_stabilization = False
        
        self.sim, self.scene = scene.create_isaaclab_sim_and_scene(sim_cfg, scene_cfg)

        # Initialize robots list here so it's available before command_manager is created
        # Note: num_agents is a property defined in base._Env that reads from self.cfg
        num_agents = self.cfg.get("num_agents", 1)
        self.robots = [self.scene.articulations[f"robot_{i}"] for i in range(num_agents)]


        # set camera view for "/OmniverseKit_Persp" camera
        self.sim.set_camera_view(eye=self.cfg.viewer.eye, target=self.cfg.viewer.lookat)
        try:
            import omni.replicator.core as rep
            # create render product
            self._render_product = rep.create.render_product(
                "/OmniverseKit_Persp", tuple(self.cfg.viewer.resolution)
            )
            # create rgb annotator -- used to read data from the render product
            self._rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
            self._rgb_annotator.attach([self._render_product])
        except ModuleNotFoundError as e:
            print("Set app.enable_cameras=true to use cameras.")
        
        try:
            from active_adaptation.utils.debug import DebugDraw
            # task.debug_draw=false disables all debug visualization in the GUI
            debug_draw_enabled = bool(self.cfg.get("debug_draw", True))
            self.debug_draw = DebugDraw(enabled=debug_draw_enabled)
            if debug_draw_enabled:
                print("[INFO] Debug Draw API enabled.")
            else:
                print("[INFO] Debug Draw API disabled (task.debug_draw=false).")
        except ModuleNotFoundError:
            print()
        
        asset_meta = get_asset_meta(self.scene["robot_0"])
        path = os.path.join(os.getcwd(), "asset_meta.json")
        print(f"Saving asset meta to {path}")
        with open(path, "w") as f:
            json.dump(asset_meta, f, indent=4)

    def _reset_idx(self, env_ids: torch.Tensor):
        """Reset environments by physical environment IDs.

        Args:
            env_ids: Physical environment IDs to reset (shape: [N] where N <= num_physical_envs)
        """
        init_root_states = self.command_manager.sample_init(env_ids)
        if init_root_states is not None:
            for agent_idx, robot in enumerate(self.robots):
                if not robot.is_fixed_base:
                    robot.write_root_state_to_sim(
                        init_root_states[agent_idx],
                        env_ids=env_ids
                    )
        # reset the stats of every agent of the reset scenes (B1 layout)
        for agent_idx in range(self.num_agents):
            agent_env_ids = env_ids + agent_idx * self.num_physical_envs
            self.stats[agent_env_ids] = 0.

    def render(self, mode: str="human"):
        return super().render(mode)

