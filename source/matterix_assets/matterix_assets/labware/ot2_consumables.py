# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the OT-2 pipette tips and 96-tip rack.

The following configurations are available:

* :obj:`OT2_TIP_RACK_CFG`: Empty 96-tip rack as a single dynamic rigid body
* :obj:`OT2_PIPETTE_TIP_CFG`: Single pipette tip as a dynamic rigid body
* :obj:`OT2_TIP_RACK_WITH_TIPS_CFG`: Rack loaded with 96 tips, as a collection of 97 independent rigid bodies

"""

from matterix_assets import MATTERIX_ASSETS_DATA_DIR

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass

from ..matterix_rigid_object import MatterixRigidObjectCfg
from ..matterix_rigid_object_collection import MatterixRigidObjectCollectionCfg

##
# Configuration
##

default_prim_path = MatterixRigidObjectCfg().prim_path + "_Labware"


@configclass
class OT2_TIP_RACK_CFG(MatterixRigidObjectCfg):
    """Empty 96-tip rack; mass and collision geometry come from the USD."""

    prim_path = default_prim_path  # User-defined object name is appended to the default prim path
    usd_path = f"{MATTERIX_ASSETS_DATA_DIR}/labware/ot2-tiprack-96/ot2-tiprack-96-inst.usda"
    frames = {}
    semantic_tags = [("class", "tip_rack"), ("vendor", "opentrons"), ("robot", "ot2")]

    def __post_init__(self):
        super().__post_init__()
        # keep the USD-authored mass and collider; only force a dynamic (non-kinematic) body
        self.spawn.collision_props = None
        self.spawn.mass_props = None
        self.spawn.rigid_props = sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False
        )


@configclass
class OT2_PIPETTE_TIP_CFG(MatterixRigidObjectCfg):
    """Single pipette tip; rigid-body, mass and collision properties come from the USD."""

    prim_path = default_prim_path  # User-defined object name is appended to the default prim path
    usd_path = f"{MATTERIX_ASSETS_DATA_DIR}/labware/ot2-pipette-tip/ot2-pipette-tip-inst.usda"
    mass = 0.0005  # Mass of the tip in kg
    semantic_tags = [("class", "pipette_tip"), ("vendor", "opentrons"), ("robot", "ot2")]

    def __post_init__(self):
        super().__post_init__()
        # keep the USD-authored rigid-body, mass and collision APIs
        self.spawn.rigid_props = None
        self.spawn.collision_props = None
        self.spawn.mass_props = None


@configclass
class OT2_TIP_RACK_WITH_TIPS_CFG(MatterixRigidObjectCollectionCfg):
    """Rack loaded with 96 tips: the rack and each tip (``Tips__A1`` .. ``Tips__H12``) are independent bodies."""

    usd_path: str = f"{MATTERIX_ASSETS_DATA_DIR}/labware/ot2-tiprack-96/ot2-tiprack-96-with-tips-inst.usda"
    prim_path: str = "{ENV_REGEX_NS}/RigidObjects_Labware"
    include_prim_path_regex: str | None = r"^(?:Rack|Tips/(?:[A-H](?:[1-9]|1[0-2])))$"
    semantic_tags: list[tuple[str, str]] = [("class", "tip_rack_with_tips"), ("vendor", "opentrons"), ("robot", "ot2")]
