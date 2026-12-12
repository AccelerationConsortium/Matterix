# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""No-robot drop test for the OT-2 rack loaded with 96 tips.

Five loaded racks stand in a row on the Thorlabs table. The first is seated on the
surface; the others start 2, 5, 10 and 15 cm above it and fall under gravity,
so rack/tip/table contact can be compared across impact speeds.
"""

from matterix.envs import LightStateCfg, MatterixBaseEnvCfg
from matterix_assets.infrastructure.tables import TABLE_THORLABS_75X90_INST_Cfg
from matterix_assets.labware import OT2_TIP_RACK_WITH_TIPS_CFG
from matterix_sm import WaitCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import DatasetExportMode
from isaaclab.sim import RenderCfg
from isaaclab.utils import configclass

# Upper face of the table's collision cube when the table root is at the origin.
# The rack origin is its bottom face, so z = _WORK_SURFACE_Z means seated on the table.
_WORK_SURFACE_Z = -0.0127

# Drop heights above the table surface, in metres (0.0 = resting on the table).
DROP_HEIGHTS_M = (0.0, 0.02, 0.05, 0.10, 0.15)

# The table top spans x in [-0.18, 0.72] m; a loaded rack is 0.085 m along x.
# 0.15 m pitch leaves ~6.5 cm between racks and keeps the outer racks ~5 cm from the edges.
_FIRST_RACK_X = -0.08
_RACK_PITCH_X = 0.15

# Bottom of the table legs (casters) when the table root is at the origin; the floor's top face sits here.
_FLOOR_Z = -0.795
_FLOOR_THICKNESS = 0.02

# Floor grid: thin lines every 0.25 m, bolder every 1 m, over a 12 m square centred under the two tables.
_GRID_CENTER_XY = (0.27, 0.0)
_GRID_HALF_SIZE = 6.0
_GRID_PITCH = 0.25
_GRID_MAJOR_EVERY = 4

# Cone lights: 1.3 m above the table centre; emit straight down (local -Z) with the identity orientation.
_TABLE_CENTER_X = 0.27
_SPOT_HEIGHT = 1.3
_SPOT_INTENSITY = 1.8e7  # sphere-light radiance; ~100x more than a dome/distant light of similar brightness


def _spawn_spot_light(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn a sphere light and shape it into a cone (UsdLux ShapingAPI). It emits along its local -Z axis."""
    from pxr import UsdLux

    base_cfg = sim_utils.SphereLightCfg(
        color=cfg.color,
        intensity=cfg.intensity,
        radius=cfg.radius,
        enable_color_temperature=cfg.enable_color_temperature,
        color_temperature=cfg.color_temperature,
    )
    prim = sim_utils.spawn_light(prim_path, base_cfg, translation=translation, orientation=orientation, **kwargs)
    shaping = UsdLux.ShapingAPI.Apply(prim)
    shaping.CreateShapingConeAngleAttr(cfg.cone_angle)
    shaping.CreateShapingConeSoftnessAttr(cfg.cone_softness)
    return prim


@configclass
class SpotLightCfg(sim_utils.SphereLightCfg):
    """Cone-shaped light: ``cone_angle`` is the half-angle in degrees; the beam fades out over the outer
    ``cone_softness`` fraction of it (0 = hard edge, 1 = fades from the axis)."""

    func: object = _spawn_spot_light
    cone_angle: float = 30.0
    cone_softness: float = 0.5


def _rack_name(height_m: float) -> str:
    return f"rack_drop_{round(height_m * 100):02d}cm"


def _floor_grid_lines() -> dict[str, AssetBaseCfg]:
    """Visual-only grid lines lying on the floor (no collision)."""
    lines = {}
    n = int(round(_GRID_HALF_SIZE / _GRID_PITCH))
    length = 2 * _GRID_HALF_SIZE
    z = _FLOOR_Z + 0.0005  # 1 mm thick, its lower half buried in the floor
    for i in range(-n, n + 1):
        major = i % _GRID_MAJOR_EVERY == 0
        width = 0.010 if major else 0.004
        material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.34, 0.42, 0.48) if major else (0.24, 0.29, 0.33), roughness=0.8
        )
        offset = i * _GRID_PITCH
        for axis, size, pos in (
            ("x", (width, length, 0.001), (_GRID_CENTER_XY[0] + offset, _GRID_CENTER_XY[1], z)),
            ("y", (length, width, 0.001), (_GRID_CENTER_XY[0], _GRID_CENTER_XY[1] + offset, z)),
        ):
            name = f"floor_line_{axis}_{i + n:02d}"
            lines[name] = AssetBaseCfg(
                prim_path=f"/World/FloorGrid/{name}",
                init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                spawn=sim_utils.CuboidCfg(size=size, visual_material=material),
            )
    return lines


@configclass
class MatterixOT2TipRackDropEnvCfg(MatterixBaseEnvCfg):
    """Five loaded racks dropped onto the table from 0, 2, 5, 10 and 15 cm."""

    # With 2 envs, Isaac Lab places env origins at x = +/-env_spacing/2. The table is 0.9 m along x,
    # so 1.1 m leaves a 0.2 m gap and both tables fit in one side view.
    env_spacing = 1.1
    episode_length_s = 10.0
    # IsaacLab 3 default grid USD is incompatible with this runtime; the table is the surface under test.
    disable_default_ground_plane_collision = True

    objects = {
        "table": TABLE_THORLABS_75X90_INST_Cfg(pos=(0.0, 0.0, 0.0)),
        **{
            _rack_name(h): OT2_TIP_RACK_WITH_TIPS_CFG(pos=(_FIRST_RACK_X + i * _RACK_PITCH_X, 0.0, _WORK_SURFACE_Z + h))
            for i, h in enumerate(DROP_HEIGHTS_M)
        },
    }

    # Stage lighting: a plain dome light gives faint ambient light, and one
    # warm cone light per table makes a pool of light that falls off into the dark floor. Lights are fixed in
    # world space (not per env): the two spots sit above the two tables of the 2-env layout, whose env origins
    # are at x = +/- env_spacing / 2 (the second spot lights an empty floor when running a single env).
    lights = {
        "dome": LightStateCfg(light=sim_utils.DomeLightCfg(color=(0.03, 0.03, 0.03), intensity=900.0)),
        **{
            f"spot_{i}": LightStateCfg(
                light=SpotLightCfg(
                    color=(1.0, 0.93, 0.82), intensity=_SPOT_INTENSITY, radius=0.05, cone_angle=27.0, cone_softness=0.6
                ),
                pos=(origin_x + _TABLE_CENTER_X, 0.0, _SPOT_HEIGHT),
            )
            for i, origin_x in enumerate((env_spacing / 2, -env_spacing / 2))
        },
    }

    workflows = {
        "drop_tip_racks": [
            WaitCfg(
                description="Drop the racks from 0-15 cm and let racks and tips settle on the table",
                duration=5.0,
            ),
        ]
    }

    def __post_init__(self):
        super().__post_init__()
        # Isaac Sim 5.1 removed the legacy fractional-cutout carb setting used by MatterixBaseEnvCfg.
        self.sim.render = RenderCfg()
        # Small rack/tip contacts need the 240 Hz step used by the OT-2 scene.
        self.sim.dt = 1.0 / 240.0
        self.decimation = 20
        # Render every 2 physics steps: videos are captured at 120 fps, so impacts are not skipped.
        self.sim.render_interval = 2
        # Side view from -y, slightly above and pitched ~14 deg down: both tables, the floor, framing both envs (tables span x = -0.73 to 1.27 m with
        # 2 envs) so drop heights and bounces are visible. With 1 env the row is still in view, just smaller.
        self.viewer.eye = (0.27, -2.9, 0.60)
        self.viewer.lookat = (0.27, 0.0, -0.12)
        self.viewer.resolution = (1920, 1080)
        # Dark blue-grey floor at the table feet, shared by all envs. It is 400 m wide so its far edge meets the horizon (a small floor leaves a dark band between it and the sky). It has collision so a rack that leaves
        # the table lands on it (the default grid ground plane is disabled for this runtime).
        self.scene.floor = AssetBaseCfg(
            prim_path="/World/Floor",
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, _FLOOR_Z - _FLOOR_THICKNESS / 2)),
            spawn=sim_utils.CuboidCfg(
                size=(400.0, 400.0, _FLOOR_THICKNESS),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.17, 0.20), roughness=0.7),
            ),
        )
        for name, line_cfg in _floor_grid_lines().items():
            setattr(self.scene, name, line_cfg)
        # Inspection only, not a data-collection workflow.
        self.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
