# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""No-robot visual inspection environment for the OT-2 tip-rack assets."""

from matterix.envs import MatterixBaseEnvCfg
from matterix_assets.infrastructure.tables import TABLE_THORLABS_75X90_INST_Cfg
from matterix_assets.labware import OT2_TIP_RACK_WITH_TIPS_CFG
from matterix_sm import WaitCfg

from isaaclab.managers import DatasetExportMode
from isaaclab.sim import RenderCfg
from isaaclab.utils import configclass

# Use the Matterix-owned Thorlabs table rather than the external Seattle table:
# the former authors a rigid body fixed to world and an explicit collision cube.
# The collision cube has a world-space upper face at z = -0.0127 m when the
# table root is at the origin. The rack origin is its bottom face, so it starts
# seated on that surface instead of floating or being dropped into contact.
_TABLE_Z = 0.0
_WORK_SURFACE_Z = -0.0127
_RACK_POS = (0.274, 0.0, _WORK_SURFACE_Z)


@configclass
class MatterixOT2TipRackSceneEnvCfg(MatterixBaseEnvCfg):
    """Scene-only OT-2 rack and nested-tip environment for WebRTC inspection."""

    env_spacing = 2.5
    episode_length_s = 45.0
    # IsaacLab 3 default grid USD is incompatible with this runtime. The Thorlabs
    # table below is the real collider and the surface under qualification.
    disable_default_ground_plane_collision = True

    objects = {
        # This Matterix-owned table carries the collision surface under test.
        "table": TABLE_THORLABS_75X90_INST_Cfg(pos=(0.0, 0.0, _TABLE_Z)),
        "tip_rack_with_tips": OT2_TIP_RACK_WITH_TIPS_CFG(pos=_RACK_POS),
    }

    workflows = {
        "inspect_tip_rack": [
            WaitCfg(
                description="Let the rack and independent tips settle under gravity for visual inspection",
                duration=30.0,
            ),
        ]
    }

    def __post_init__(self):
        super().__post_init__()
        # Isaac Sim 5.1 removed the legacy fractional-cutout carb setting used
        # by MatterixBaseEnvCfg; this scene does not need that setting.
        self.sim.render = RenderCfg()
        # Resolve the small rack/tip contact surfaces at 240 Hz. Keep the
        # existing control period while qualifying contact-only support; no
        # rack-to-tip constraints are installed in this scene.
        self.sim.dt = 1.0 / 240.0
        self.decimation = 20
        # This is an inspection scene, not a data-collection workflow.
        self.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
