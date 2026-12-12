# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
import os

from . import (
    test_franka_beaker_lift,
    test_franka_beakers,
    test_ot2_tip_rack_drop,
    test_ot2_tip_rack_scene,
    test_particle_systems,
    test_semantics_heat_transfer,
)

##
# Register Gym environments.
##

gym.register(
    id="Matterix-Test-Beakers-Franka-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_franka_beakers.FrankaBeakersEnvTestCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Matterix-OT2-TipRack-Scene-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_ot2_tip_rack_scene.MatterixOT2TipRackSceneEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Matterix-OT2-TipRack-Drop-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_ot2_tip_rack_drop.MatterixOT2TipRackDropEnvCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Matterix-Test-Particle-systems-Franka-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_particle_systems.FrankaBeakersParticleSystemsEnvTestCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Matterix-Test-Beaker-Lift-Franka-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_franka_beaker_lift.FrankaBeakerLiftEnvTestCfg,
    },
    disable_env_checker=True,
)

gym.register(
    id="Matterix-Test-Semantics-Heat-Transfer-Franka-v1",
    entry_point="matterix.envs:MatterixBaseEnv",
    kwargs={
        "env_cfg_entry_point": test_semantics_heat_transfer.FrankaBeakerHeaterSemanticsEnvTestCfg,
    },
    disable_env_checker=True,
)
