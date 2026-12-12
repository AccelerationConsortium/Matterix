# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import gymnasium as gym
import math

# needed to import for allowing type-hinting: np.ndarray | None
import numpy as np
import os
import torch
from collections.abc import Sequence
from typing import Any, ClassVar

from isaacsim.core.version import get_version
from matterix.managers.semantics import SemanticManager
from matterix.particle_systems import Particles
from matterix.utils.real_time_video_recorder import RealTimeVideoRecorder
from matterix_assets import MatterixArticulationCfg, MatterixRigidObjectCfg, MatterixStaticObjectCfg
from matterix_assets.matterix_rigid_object_collection import (
    MatterixRigidObjectCollectionCfg,
    RigidObjectCollectionManifest,
    RigidObjectCollectionView,
    materialize_rigid_object_collection,
)

from isaaclab.assets import AssetBaseCfg, RigidObjectCollectionCfg
from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn
from isaaclab.envs.manager_based_env import ManagerBasedEnv
from isaaclab.managers import (
    CommandManager,
    CurriculumManager,
    DatasetExportMode,
    RewardManager,
    SceneEntityCfg,
    TerminationManager,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import GroundPlaneCfg
from isaaclab.ui.widgets import ManagerLiveVisualizer

from .matterix_base_env_cfg import MatterixBaseEnvCfg


class MatterixBaseEnv(ManagerBasedEnv, gym.Env):
    """The superclass for the manager-based workflow reinforcement learning-based environments.

    This class inherits from :class:`ManagerBasedEnv` and implements the core functionality for
    reinforcement learning-based environments. It is designed to be used with any RL
    library. The class is designed to be used with vectorized environments, i.e., the
    environment is expected to be run in parallel with multiple sub-environments. The
    number of sub-environments is specified using the ``num_envs``.

    Each observation from the environment is a batch of observations for each sub-
    environments. The method :meth:`step` is also expected to receive a batch of actions
    for each sub-environment.

    While the environment itself is implemented as a vectorized environment, we do not
    inherit from :class:`gym.vector.VectorEnv`. This is mainly because the class adds
    various methods (for wait and asynchronous updates) which are not required.
    Additionally, each RL library typically has its own definition for a vectorized
    environment. Thus, to reduce complexity, we directly use the :class:`gym.Env` over
    here and leave it up to library-defined wrappers to take care of wrapping this
    environment for their agents.

    Note:
        For vectorized environments, it is recommended to **only** call the :meth:`reset`
        method once before the first call to :meth:`step`, i.e. after the environment is created.
        After that, the :meth:`step` function handles the reset of terminated sub-environments.
        This is because the simulator does not support resetting individual sub-environments
        in a vectorized environment.

    """

    is_vector_env: ClassVar[bool] = True
    """Whether the environment is a vectorized environment."""
    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": [None, "human", "rgb_array"],
        "isaac_sim_version": get_version(),
    }
    """Metadata for the environment."""

    cfg: MatterixBaseEnvCfg
    """Configuration for the environment."""

    semantic_manager: SemanticManager
    """semantic manager for the environment."""

    rigid_object_collection_manifests: dict[str, RigidObjectCollectionManifest]
    """Stable child manifests for rigid object collections keyed by scene name."""

    def __init__(self, cfg: MatterixBaseEnvCfg, render_mode: str | None = None, **kwargs):
        """Initialize the environment.

        Args:
            cfg: The configuration for the environment.
            render_mode: The render mode for the environment. Defaults to None, which
                is similar to ``"human"``.
        Raises:
            RuntimeError: If a simulation context already exists. The environment must always create one
                since it configures the simulation context and controls the simulation.
        """
        # -- counter for curriculum
        self.common_step_counter = 0

        # Matterix's custom PhysX particle systems use the CPU tensor pipeline.
        # The environment config disables Fabric separately for particle scenes.
        if cfg.enable_particles:
            cfg.sim.device = "cpu"

        # check that the config is valid
        self.cfg = cfg

        print("-------------------------------")
        print("[INFO]: Initializing the environment...")
        print("[INFO]: Number of environments ", self.cfg.scene.num_envs)
        self.setup_scene()
        self.setup_recorder()

        # initialize the base class to setup the scene.
        super().__init__(cfg=cfg)

        print("[INFO]: Number of environments ", self.cfg.scene.num_envs)
        print("-------------------------------")
        # store the render mode
        self.render_mode = render_mode

        # initialize data and constants
        # -- init buffers
        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # -- set the framerate of the gym video recorder wrapper so that the playback speed of the produced video matches the simulation
        self.metadata["render_fps"] = 1 / self.step_dt

        print("[INFO]: Completed setting up the environment...")

        self.particle_systems: dict[str, Particles] = {}

        for particle_name, particle_cfg in self.cfg.particle_systems.items():
            self.particle_systems[particle_name] = Particles(particle_name, particle_cfg, self)

        self.spawn_reserve_particle_systems()
        self.semantic_manager = SemanticManager(self)
        self.semantic_manager.initialize()

        # video recorder; idle until start_recording() (see start_recording/save_video)
        self._video_recorder = RealTimeVideoRecorder(self)

    """
    Properties.
    """

    @property
    def max_episode_length_s(self) -> float:
        """Maximum episode length in seconds."""
        return self.cfg.episode_length_s

    @property
    def max_episode_length(self) -> int:
        """Maximum episode length in environment steps."""
        return math.ceil(self.max_episode_length_s / self.step_dt)

    """
    Operations - Setup.
    """

    def load_managers(self):
        # note: this order is important since observation manager needs to know the command and action managers
        # and the reward manager needs to know the termination manager
        # -- command manager
        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)

        # call the parent class to load the managers for observations and actions.
        super().load_managers()

        # prepare the managers
        # -- termination manager
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        # -- reward manager
        self.reward_manager = RewardManager(self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        # -- curriculum manager
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)

        # setup the action and observation spaces for Gym
        self._configure_gym_env_spaces()

        # perform events at the start of the simulation
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")

    def setup_manager_visualizers(self):
        """Creates live visualizers for manager terms."""

        self.manager_visualizers = {
            "action_manager": ManagerLiveVisualizer(manager=self.action_manager),
            "observation_manager": ManagerLiveVisualizer(manager=self.observation_manager),
            "command_manager": ManagerLiveVisualizer(manager=self.command_manager),
            "termination_manager": ManagerLiveVisualizer(manager=self.termination_manager),
            "reward_manager": ManagerLiveVisualizer(manager=self.reward_manager),
            "curriculum_manager": ManagerLiveVisualizer(manager=self.curriculum_manager),
            "event_manager": ManagerLiveVisualizer(manager=self.event_manager),
            "recorder_manager": ManagerLiveVisualizer(manager=self.recorder_manager),
        }

    """
    Operations - MDP
    """

    def step(self, action: torch.Tensor | None, semantic_actions: list | None = None) -> VecEnvStepReturn:
        """Execute one time-step of the environment's dynamics and reset terminated environments.

        Unlike the :class:`ManagerBasedEnv.step` class, the function performs the following operations:

        1. Process the actions.
        2. Perform physics stepping.
        3. Perform rendering if gui is enabled.
        4. Update the environment counters and compute the rewards and terminations.
        5. Reset the environments that terminated.
        6. Compute the observations.
        7. Return the observations, rewards, resets and extras.

        Args:
            action: The actions to apply on the environment. Shape is (num_envs, action_dim).
                May be None only when the environment has no action terms (no controllable agents,
                e.g. a scene-only workflow running Wait or semantic actions).
            semantic_actions: Optional list of SemanticInfo objects describing semantic state
                changes to apply this step (e.g., temperature changes, contact events). If None,
                no semantic actions are applied. Typically provided by StateMachine.

        Returns:
            A tuple containing the observations, rewards, resets (terminated and truncated) and extras.
        """
        # process actions
        if action is None:
            if self.action_manager.total_action_dim != 0:
                raise ValueError(
                    "action=None is only valid when the environment has no action terms (no controllable agents);"
                    f" expected an action of shape ({self.num_envs}, {self.action_manager.total_action_dim})."
                )
            action = torch.empty(self.num_envs, 0, device=self.device)
        self.action_manager.process_action(action.to(self.device))

        self.recorder_manager.record_pre_step()

        # check if we need to do rendering within the physics loop
        # note: checked here once to avoid multiple checks within the loop
        is_rendering = self.sim.is_rendering or self._video_recorder.is_recording

        # perform physics stepping
        for _ in range(self.cfg.decimation):
            self._sim_step_counter += 1
            # set actions into buffers
            self.action_manager.apply_action()
            # set actions into simulator
            self.scene.write_data_to_sim()
            # simulate
            self.sim.step(render=False)
            # render between steps only if the GUI or an RTX sensor needs it
            # note: we assume the render interval to be the shortest accepted rendering interval.
            #    If a camera needs rendering at a faster frequency, this will lead to unexpected behavior.
            if self._sim_step_counter % self.cfg.sim.render_interval == 0 and is_rendering:
                self.sim.render()
                self._video_recorder.capture_step()
            # update buffers at sim dt
            self.scene.update(dt=self.physics_dt)

        # Update semantic states (temperature, heat transfer, etc.)
        # Pass semantic actions from state machine (if any)
        self.semantic_manager.step(semantic_actions=semantic_actions)
        # post-step:
        # -- update env counters (used for curriculum generation)
        self.episode_length_buf += 1  # step in current episode (per env)
        self.common_step_counter += 1  # total step (common for all envs)
        # -- check terminations
        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        # -- reward computation
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)

        if len(self.recorder_manager.active_terms) > 0:
            # update observations for recording if needed
            self.obs_buf = self.observation_manager.compute()
            self.recorder_manager.record_post_step()

        # -- reset envs that terminated/timed-out and log the episode information
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
        if len(reset_env_ids) > 0:
            # trigger recorder terms for pre-reset calls
            self.recorder_manager.record_pre_reset(reset_env_ids)

            self._reset_idx(reset_env_ids)
            # update articulation kinematics
            self.scene.write_data_to_sim()
            self.sim.forward()

            # if sensors are added to the scene, make sure we render to reflect changes in reset
            if self.has_rtx_sensors and self.cfg.rerender_on_reset:
                self.sim.render()

            # trigger recorder terms for post-reset calls
            self.recorder_manager.record_post_reset(reset_env_ids)

        # -- update command
        self.command_manager.compute(dt=self.step_dt)
        # -- step interval events
        if "interval" in self.event_manager.available_modes:
            self.event_manager.apply(mode="interval", dt=self.step_dt)
        # -- compute observations
        # note: done after reset to get the correct observations for reset envs
        self.obs_buf = self.observation_manager.compute()

        # return observations, rewards, resets and extras
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_terminated,
            self.reset_time_outs,
            self.extras,
        )

    """
    Operations - Video recording.
    """

    def start_recording(self) -> None:
        """Begin buffering frames from every subsequent ``step()``."""
        self._video_recorder.start()

    def save_video(self, path: str) -> None:
        """Flush buffered frames to an mp4 at ``path`` and stop recording."""
        self._video_recorder.save(path)

    def stop_recording(self) -> None:
        """Discard any buffered frames without saving."""
        self._video_recorder.stop()

    def render(self, recompute: bool = False) -> np.ndarray | None:
        """Run rendering without stepping through the physics.

        By convention, if mode is:

        - **human**: Render to the current display and return nothing. Usually for human consumption.
        - **rgb_array**: Return an numpy.ndarray with shape (x, y, 3), representing RGB values for an
          x-by-y pixel image, suitable for turning into a video.

        Args:
            recompute: Whether to force a render even if the simulator has already rendered the scene.
                Defaults to False.

        Returns:
            The rendered image as a numpy array if mode is "rgb_array". Otherwise, returns None.

        Raises:
            RuntimeError: If mode is set to "rgb_data" and simulation render mode does not support it.
                In this case, the simulation render mode must be set to ``RenderMode.PARTIAL_RENDERING``
                or ``RenderMode.FULL_RENDERING``.
            NotImplementedError: If an unsupported rendering mode is specified.
        """
        # run a rendering step of the simulator
        # if we have rtx sensors, we do not need to render again sin
        if not self.has_rtx_sensors and not recompute:
            self.sim.render()
        # decide the rendering mode
        if self.render_mode == "human" or self.render_mode is None:
            return None
        elif self.render_mode == "rgb_array":
            # check that if any render could have happened
            if not self.sim.can_render_rgb_array():
                raise RuntimeError(
                    f"Cannot render '{self.render_mode}' because the simulation context does not support RGB-array"
                    " rendering. Enable a GUI, offscreen rendering, or an active visualizer. If running headless,"
                    " make sure --enable_cameras is set."
                )
            # create the annotator if it does not exist
            if not hasattr(self, "_rgb_annotator"):
                import omni.replicator.core as rep
                from isaacsim.core.rendering_manager import ViewportManager

                # aim the capture camera at cfg.viewer (headless has no viewport controller to do it)
                ViewportManager.set_camera_view(
                    self.cfg.viewer.cam_prim_path, eye=list(self.cfg.viewer.eye), target=list(self.cfg.viewer.lookat)
                )
                # create render product
                self._render_product = rep.create.render_product(
                    self.cfg.viewer.cam_prim_path, self.cfg.viewer.resolution
                )
                # create rgb annotator -- used to read data from the render product
                self._rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
                self._rgb_annotator.attach([self._render_product])
            # obtain the rgb data
            rgb_data = self._rgb_annotator.get_data()
            # convert to numpy array
            rgb_data = np.frombuffer(rgb_data, dtype=np.uint8).reshape(*rgb_data.shape)
            # return the rgb data
            # note: initially the renerer is warming up and returns empty data
            if rgb_data.size == 0:
                return np.zeros(
                    (self.cfg.viewer.resolution[1], self.cfg.viewer.resolution[0], 3),
                    dtype=np.uint8,
                )
            else:
                return rgb_data[:, :, :3]
        else:
            raise NotImplementedError(
                f"Render mode '{self.render_mode}' is not supported. Please use: {self.metadata['render_modes']}."
            )

    def close(self):
        if not self._is_closed:
            # destructor is order-sensitive
            del self.command_manager
            del self.reward_manager
            del self.termination_manager
            del self.curriculum_manager
        # call the parent class to close the environment
        super().close()

    """
    Helper functions.
    """

    def _configure_gym_env_spaces(self):
        """Configure the action and observation spaces for the Gym environment."""
        # observation space (unbounded since we don't impose any limits)
        self.single_observation_space = gym.spaces.Dict()
        for (
            group_name,
            group_term_names,
        ) in self.observation_manager.active_terms.items():
            # extract quantities about the group
            has_concatenated_obs = self.observation_manager.group_obs_concatenate[group_name]
            group_dim = self.observation_manager.group_obs_dim[group_name]
            # check if group is concatenated or not
            # if not concatenated, then we need to add each term separately as a dictionary
            if has_concatenated_obs:
                self.single_observation_space[group_name] = gym.spaces.Box(low=-np.inf, high=np.inf, shape=group_dim)
            else:
                self.single_observation_space[group_name] = gym.spaces.Dict({
                    term_name: gym.spaces.Box(low=-np.inf, high=np.inf, shape=term_dim)
                    for term_name, term_dim in zip(group_term_names, group_dim)
                })
        # action space (unbounded since we don't impose any limits)
        action_dim = sum(self.action_manager.action_term_dim)
        self.single_action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(action_dim,))

        # batch the spaces for vectorized environments
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

    def _reset_idx(self, env_ids: Sequence[int]):
        """Reset environments based on specified indices.

        Args:
            env_ids: List of environment ids which must be reset
        """

        # update the curriculum for environments that need a reset
        self.curriculum_manager.compute(env_ids=env_ids)
        # reset the internal buffers of the scene elements
        self.scene.reset(env_ids)
        # reset the particle systems in the scene
        for particle_system in self.particle_systems.values():
            particle_system.reset(env_ids=env_ids)
        for particle_system in self.reserved_particle_systems.values():
            particle_system.reset(env_ids=env_ids)

        # reset semantic states to initial values BEFORE event terms fire
        # EventTerms (e.g. randomize_temperature) run next and may override specific assets
        self.semantic_manager.reset(env_ids)

        # apply events such as randomizations for environments that need a reset
        if "reset" in self.event_manager.available_modes:
            env_step_count = self._sim_step_counter // self.cfg.decimation
            self.event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=env_step_count)

        # iterate over all managers and reset them
        # this returns a dictionary of information which is stored in the extras
        # note: This is order-sensitive! Certain things need be reset before others.
        self.extras["log"] = dict()
        # -- observation manager
        info = self.observation_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- action manager
        info = self.action_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- rewards manager
        info = self.reward_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- curriculum manager
        info = self.curriculum_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- command manager
        info = self.command_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- event manager
        info = self.event_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- termination manager
        info = self.termination_manager.reset(env_ids)
        self.extras["log"].update(info)
        # -- recorder manager
        info = self.recorder_manager.reset(env_ids)
        self.extras["log"].update(info)

        # reset the episode length buffer
        self.episode_length_buf[env_ids] = 0

    def reset(
        self,
        seed: int | None = None,
        env_ids: Sequence[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[VecEnvObs, dict]:
        """Resets the specified environments and returns observations.

        This function calls the :meth:`_reset_idx` function to reset the specified environments.
        However, certain operations, such as procedural terrain generation, that happened during initialization
        are not repeated.

        Args:
            seed: The seed to use for randomization. Defaults to None, in which case the seed is not set.
            env_ids: The environment ids to reset. Defaults to None, in which case all environments are reset.
            options: Additional information to specify how the environment is reset. Defaults to None.

                Note:
                    This argument is used for compatibility with Gymnasium environment definition.

        Returns:
            A tuple containing the observations and extras.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)

        if self.recorder_manager is not None:
            # trigger recorder terms for pre-reset calls
            self.recorder_manager.record_pre_reset(env_ids, force_export_or_skip=False)

        # set the seed
        if seed is not None:
            self.seed(seed)

        # reset state of scene (this includes applying reset events for randomization)
        # note: semantic_manager.reset() is called inside _reset_idx() before event terms fire
        self._reset_idx(env_ids)

        # update articulation kinematics
        self.scene.write_data_to_sim()
        self.sim.forward()
        # if sensors are added to the scene, make sure we render to reflect changes in reset
        if self.has_rtx_sensors and self.cfg.rerender_on_reset:
            self.sim.render()
        # trigger recorder terms for post-reset calls
        self.recorder_manager.record_post_reset(env_ids)

        # compute observations
        self.obs_buf = self.observation_manager.compute()

        if self.cfg.wait_for_textures and self.has_rtx_sensors:
            while self.sim.physics_manager.assets_loading():
                self.sim.render()

        # return observations
        return self.obs_buf, self.extras

    def add_action_terms(self, actions, scene):
        for asset_name, asset_cfg in scene.__dict__.items():
            if isinstance(asset_cfg, MatterixArticulationCfg):
                for term_name, term in asset_cfg.action_terms.items():
                    term.asset_name = asset_name
                    setattr(actions, f"Actions_{asset_name}_{term_name}", term)

    def add_event_terms(self, events, scene):
        for asset_name, asset_cfg in scene.__dict__.items():
            if isinstance(
                asset_cfg,
                (
                    MatterixArticulationCfg,
                    MatterixRigidObjectCfg,
                    MatterixStaticObjectCfg,
                    RigidObjectCollectionCfg,
                ),
            ):
                for term_name, term in asset_cfg.event_terms.items():
                    term.params["asset_cfg"] = SceneEntityCfg(asset_name)
                    setattr(events, f"Events_{asset_name}_{term_name}", term)

    def setup_scene(self):
        # Keep assets a task config added directly to cfg.scene (e.g. a custom floor) when the scene is rebuilt.
        extra_scene_assets = {
            name: value for name, value in vars(self.cfg.scene).items() if isinstance(value, AssetBaseCfg)
        }
        self.cfg.scene = InteractiveSceneCfg(self.cfg.scene.num_envs, self.cfg.env_spacing, self.cfg.replicate_physics)
        for name, asset_cfg in extra_scene_assets.items():
            setattr(self.cfg.scene, name, asset_cfg)
        self.rigid_object_collection_manifests = {}
        # populate scene with articulated asset configs
        for asset_name, asset_cfg in self.cfg.articulated_assets.items():
            asset_cfg.prim_path += f"_{asset_name}"
            setattr(self.cfg.scene, asset_name, asset_cfg)
            # populate scene with sensors attached to the articulated assets
            for sensor_name, sensor_cfg in asset_cfg.sensors.items():
                sensor_cfg.prim_path = asset_cfg.prim_path + sensor_cfg.prim_path
                sensor_name = f"{sensor_name}_{asset_name}"

                for target in sensor_cfg.target_frames:
                    target.prim_path = asset_cfg.prim_path + target.prim_path
                setattr(self.cfg.scene, sensor_name, sensor_cfg)

        # populate scene with rigid asset configs
        for asset_name, asset_cfg in self.cfg.objects.items():
            asset_cfg.prim_path += f"_{asset_name}"
            if isinstance(asset_cfg, MatterixRigidObjectCollectionCfg):
                materialized = materialize_rigid_object_collection(asset_cfg)
                setattr(self.cfg.scene, asset_name, materialized.collection)
                self.rigid_object_collection_manifests[asset_name] = materialized.manifest
            else:
                setattr(self.cfg.scene, asset_name, asset_cfg)
            # populate scene with sensors attached to rigid assets and collections
            for sensor_name, sensor_cfg in asset_cfg.sensors.items():
                sensor_cfg.prim_path = asset_cfg.prim_path + sensor_cfg.prim_path
                sensor_name = f"{sensor_name}_{asset_name}"

                for target in sensor_cfg.target_frames:
                    target.prim_path = asset_cfg.prim_path + target.prim_path
                setattr(self.cfg.scene, sensor_name, sensor_cfg)

        for sensor_name, sensor_cfg in self.cfg.sensors.items():
            sensor_cfg.prim_path += f"_{sensor_name}"
            setattr(self.cfg.scene, sensor_name, sensor_cfg)

        self._inject_contact_sensors()

        self.add_action_terms(self.cfg.actions, self.cfg.scene)
        self.add_event_terms(self.cfg.events, self.cfg.scene)

        if not getattr(self.cfg, "disable_default_ground_plane_collision", False):
            self.cfg.scene.plane = AssetBaseCfg(
                prim_path="/World/GroundPlane",
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -1.05)),
                spawn=GroundPlaneCfg(color=(0.005, 0.015, 0.08)),
            )  # plane

        # lights

        # Loop through the existing light configurations from cfg file
        for light_name, light_cfg in self.cfg.lights.items():
            setattr(
                self.cfg.scene,
                light_name,
                AssetBaseCfg(
                    prim_path=f"/World/{light_name}",
                    spawn=light_cfg.light,
                    init_state=AssetBaseCfg.InitialStateCfg(pos=light_cfg.pos, rot=light_cfg.rot),
                ),
            )

    def rigid_object_collection_view(self, asset_name: str) -> RigidObjectCollectionView:
        """Return stable name-based child access for one rigid object collection."""
        if asset_name not in self.rigid_object_collection_manifests:
            raise KeyError(
                f"Rigid object collection {asset_name!r} is unavailable; "
                f"known collections: {list(self.rigid_object_collection_manifests)}"
            )
        return RigidObjectCollectionView(self.scene[asset_name], self.rigid_object_collection_manifests[asset_name])

    def _inject_contact_sensors(self):
        """For every asset with an IsInContactCfg, build and register a ContactSensorCfg.

        Called at the end of setup_scene() after all asset prim_paths are finalised.
        Resolves relative filter paths (e.g. "robot/panda_leftfinger", "ika_plate") to
        full scene prim paths by prepending the appropriate prefix:
          - articulated assets -> "{ENV_REGEX_NS}/Articulations_{asset_name}"
          - rigid/static objects -> "{ENV_REGEX_NS}/RigidObjects_{asset_name}"
        """
        from matterix.managers.semantics.primitive_semantics import IsInContactPhysicsCfg

        all_assets = {**self.cfg.articulated_assets, **self.cfg.objects}

        for asset_name, asset_cfg in all_assets.items():
            for sem_cfg in asset_cfg.semantics:
                if not (isinstance(sem_cfg, IsInContactPhysicsCfg) and sem_cfg.filter_prim_paths_expr):
                    continue

                # Resolve each relative filter path to a full scene prim path.
                resolved_paths = []
                for rel_path in sem_cfg.filter_prim_paths_expr:
                    contact_asset_name = rel_path.split("/")[0]
                    rest = rel_path[len(contact_asset_name) :]  # "" or "/panda_leftfinger"
                    if contact_asset_name in self.cfg.articulated_assets:
                        prefix = self.cfg.articulated_assets[contact_asset_name].prim_path
                    elif contact_asset_name in self.cfg.objects:
                        prefix = self.cfg.objects[contact_asset_name].prim_path
                    else:
                        raise ValueError(
                            f"[IsInContactCfg] filter_prim_paths_expr entry '{rel_path}' "
                            f"references unknown asset '{contact_asset_name}'. "
                            f"Available assets: {list(all_assets.keys())}"
                        )
                    resolved_paths.append(prefix + rest)

                # Build the ContactSensorCfg.
                # prim_path="" — setup_scene() already prepended the asset prim path.
                sensor_cfg = ContactSensorCfg(
                    prim_path="",
                    update_period=0.0,
                    history_length=4,
                    debug_vis=True,
                    filter_prim_paths_expr=resolved_paths,
                )

                # Register in the scene under "contact_sensor_{asset_name}".
                sensor_scene_key = f"contact_sensor_{asset_name}"
                sensor_cfg.prim_path = asset_cfg.prim_path + sensor_cfg.prim_path
                setattr(self.cfg.scene, sensor_scene_key, sensor_cfg)

                # Ensure contact sensors are activated on the asset spawn.
                if isinstance(asset_cfg, MatterixRigidObjectCollectionCfg):
                    rigid_object_collection_cfg = getattr(self.cfg.scene, asset_name)
                    for rigid_cfg in rigid_object_collection_cfg.rigid_objects.values():
                        rigid_cfg.spawn.activate_contact_sensors = True
                elif hasattr(asset_cfg, "activate_contact_sensors"):
                    asset_cfg.activate_contact_sensors = True
                elif hasattr(asset_cfg, "spawn") and hasattr(asset_cfg.spawn, "activate_contact_sensors"):
                    asset_cfg.spawn.activate_contact_sensors = True

                print(f"[setup_scene] Registered ContactSensor '{sensor_scene_key}' with filters: {resolved_paths}")
                break  # one contact sensor per asset

    def setup_recorder(self):
        """Setup the recorder manager."""
        if self.cfg.recorders is None:
            return

        if self.cfg.record_path is not None:
            output_dir = os.path.dirname(self.cfg.record_path)
            output_file_name = os.path.splitext(os.path.basename(self.cfg.record_path))[0]

            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            self.cfg.recorders.dataset_export_dir_path = output_dir
            self.cfg.recorders.dataset_filename = output_file_name
            self.cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY

    def spawn_reserve_particle_systems(self):
        self.reserved_particle_systems: dict[str, Particles] = {}
        if self.cfg.reserved_particle_systems is not None:
            if len(self.cfg.reserved_particle_systems) > 2:
                raise ValueError(
                    "Only two types of reserved particle systems are allowed: fluid and powder (max two elements)."
                )
            i = 0
            for reserved_particle_cfg in self.cfg.reserved_particle_systems:
                for _ in range(reserved_particle_cfg.num_reserved_particle_sys):
                    i += 1
                    particle_name = f"reserved_particle_{i}"
                    self.reserved_particle_systems[particle_name] = Particles(
                        name=particle_name, cfg=reserved_particle_cfg, env=self
                    )
                    print(f"[INFO] Initializing reserved particles {particle_name}.")
