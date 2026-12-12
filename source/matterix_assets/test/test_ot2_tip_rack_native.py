# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OT-2 tip-rack checks in headless Isaac Sim. Needs MATTERIX_ASSETS_DATA_DIR and CUDA."""

from __future__ import annotations

import os
import torch
from contextlib import contextmanager
from pathlib import Path

import pytest

EXPECTED_TIPS = tuple(f"Tips__{row}{column}" for row in "ABCDEFGH" for column in range(1, 13))
EXPECTED_IDS = {"Rack", *EXPECTED_TIPS}
simulation_app = None


@pytest.fixture(scope="module")
def native_runtime():
    """Start Kit once, only when a native test is actually requested."""
    if not os.environ.get("MATTERIX_ASSETS_DATA_DIR"):
        pytest.skip("requires the separately checked-out Matterix assets repository")
    from isaaclab.app import AppLauncher

    global simulation_app
    simulation_app = AppLauncher(headless=True).app
    # Keep Kit alive through pytest's verdict reporting. Native runners close
    # simulation_app afterward; Kit's fast shutdown otherwise replaces exit codes.
    return simulation_app


@pytest.fixture
def make_env(native_runtime):
    import gymnasium as gym

    import matterix
    import matterix_assets
    import matterix_tasks

    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    root = Path(os.environ["MATTERIX_PATH"]).resolve()
    for package in (matterix, matterix_assets, matterix_tasks):
        assert Path(package.__file__).resolve().is_relative_to(root / "source"), package.__file__

    @contextmanager
    def create(num_envs=2):
        cfg = parse_env_cfg("Matterix-OT2-TipRack-Scene-v1", device="cuda:0", num_envs=num_envs)
        cfg.seed = 42
        env = gym.make("Matterix-OT2-TipRack-Scene-v1", cfg=cfg).unwrapped
        try:
            env.reset()
            yield env
        finally:
            env.close()

    return create


def _tensor(value):
    return value.torch if hasattr(value, "torch") else value


def _snapshot(view):
    return (
        _tensor(view.collection.data.body_link_pose_w).clone(),
        _tensor(view.collection.data.body_com_vel_w).clone(),
    )


def _equal(actual, expected, atol=1.0e-6):
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=atol)


def _assert_dynamic_body(stage, body_path):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

    body = stage.GetPrimAtPath(body_path)
    assert body.IsValid(), body_path
    rigid = [prim for prim in Usd.PrimRange(body) if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert len(rigid) == 1, body_path
    assert rigid[0].GetAttribute("physics:rigidBodyEnabled").Get()
    assert not rigid[0].GetAttribute("physics:kinematicEnabled").Get()
    assert not rigid[0].GetAttribute("physxRigidBody:disableGravity").Get()
    assert float(rigid[0].GetAttribute("physics:mass").Get()) > 0.0
    colliders = [prim for prim in Usd.PrimRange(body) if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert colliders, body_path
    assert any(prim.GetAttribute("physics:collisionEnabled").Get() for prim in colliders)
    for prim in colliders:
        if prim.IsA(UsdGeom.Mesh):
            assert UsdGeom.Mesh(prim).GetPointsAttr().Get(), str(prim.GetPath())
            assert UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get(), str(prim.GetPath())
            assert prim.HasAPI(UsdShade.MaterialBindingAPI), str(prim.GetPath())
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            assert material, str(prim.GetPath())
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        assert material and material.GetPrim().HasAPI(UsdPhysics.MaterialAPI), str(prim.GetPath())


def _assert_no_retention_joints(stage, environment_path):
    """The table's own joint is allowed; constraints on rack/tips are not."""
    from pxr import Usd, UsdPhysics

    collection_path = f"{environment_path}/RigidObjects_Labware_tip_rack_with_tips"
    for prim in Usd.PrimRange(stage.GetPrimAtPath(environment_path)):
        if prim.IsA(UsdPhysics.Joint):
            targets = [
                str(target)
                for name in ("physics:body0", "physics:body1")
                for target in prim.GetRelationship(name).GetTargets()
            ]
            assert not any(
                target == collection_path or target.startswith(collection_path + "/") for target in targets
            ), f"Unexpected constraint: {prim.GetPath()} -> {targets}"


def test_collection_materializes_dynamic_bodies_on_centered_grid(make_env):
    """Catch wrong leaf count, static bodies, unresolved materials and slot offsets."""
    with make_env() as env:
        view = env.rigid_object_collection_view("tip_rack_with_tips")
        assert view.collection.is_initialized
        assert view.collection.num_objects == 97
        assert view.collection.num_instances == 2
        assert set(view.child_ids) == EXPECTED_IDS
        rack_pos = view.child_pose_w("Rack")[:, :3]
        for row_index, row in enumerate("ABCDEFGH"):
            for column in range(1, 13):
                xy = view.child_pose_w(f"Tips__{row}{column}")[:, :2] - rack_pos[:, :2]
                expected = torch.tensor(
                    [0.0315 - row_index * 0.009, -0.0495 + (column - 1) * 0.009], device=xy.device
                ).expand(2, -1)
                _equal(xy, expected, atol=1.0e-5)
        for index in range(2):
            path = f"/World/envs/env_{index}"
            _assert_no_retention_joints(env.sim.stage, path)
            for child in view.child_ids:
                _assert_dynamic_body(env.sim.stage, f"{path}/RigidObjects_Labware_tip_rack_with_tips/{child}")


def test_all_child_writes_observations_and_partial_full_reset(make_env):
    """Catch wrong indexed writes/observations and resets leaking across environments."""
    from matterix.envs.mdp.observations import (
        collection_object_world_pos,
        collection_object_world_pose,
        collection_object_world_quat,
    )

    with make_env() as env:
        view = env.rigid_object_collection_view("tip_rack_with_tips")
        names = tuple(view.child_ids)
        assert set(names) == EXPECTED_IDS
        defaults = _tensor(view.collection.data.default_body_pose).clone()
        defaults[..., :3] += env.scene.env_origins[:, None, :]
        default_velocity = _tensor(view.collection.data.default_body_vel).clone()
        for index, child in enumerate(EXPECTED_TIPS):
            before_pose, before_velocity = _snapshot(view)
            env_id, body_id = index % 2, view.object_id(child)
            ids = torch.tensor([env_id], device=env.device)
            target = before_pose[env_id : env_id + 1, body_id : body_id + 1].clone()
            target[..., 2] += 0.02
            velocity = torch.full((1, 1, 6), 0.01, device=env.device)
            view.write_child_pose_to_sim(child, target, env_ids=ids)
            view.write_child_velocity_to_sim(child, velocity, env_ids=ids)
            expected_pose, expected_velocity = before_pose.clone(), before_velocity.clone()
            expected_pose[env_id, body_id] = target[0, 0]
            expected_velocity[env_id, body_id] = velocity[0, 0]
            after_pose, after_velocity = _snapshot(view)
            _equal(after_pose, expected_pose)
            _equal(after_velocity, expected_velocity)
            _equal(collection_object_world_pose(env, "tip_rack_with_tips", child), expected_pose[:, body_id])
            _equal(collection_object_world_pos(env, "tip_rack_with_tips", child), expected_pose[:, body_id, :3])
            _equal(collection_object_world_quat(env, "tip_rack_with_tips", child), expected_pose[:, body_id, 3:7])
            view.write_child_pose_to_sim(child, before_pose[env_id : env_id + 1, body_id : body_id + 1], env_ids=ids)
            view.write_child_velocity_to_sim(
                child, before_velocity[env_id : env_id + 1, body_id : body_id + 1], env_ids=ids
            )
        for _ in range(10):
            env.sim.step()
            env.scene.update(env.sim.get_physics_dt())
            assert all(torch.isfinite(value).all() for value in _snapshot(view))
        other_pose, other_velocity = (value[1].clone() for value in _snapshot(view))
        env.reset(env_ids=[0])
        pose, velocity = _snapshot(view)
        _equal(pose[0], defaults[0])
        _equal(velocity[0], default_velocity[0])
        _equal(pose[1], other_pose)
        _equal(velocity[1], other_velocity)
        env.reset()
        pose, velocity = _snapshot(view)
        _equal(pose, defaults)
        _equal(velocity, default_velocity)
        assert tuple(view.child_ids) == names


def test_selected_tip_remains_independent_after_physics_step(make_env):
    """Check actual stepped isolation separately from exact indexed-write isolation."""
    with make_env() as env:
        view = env.rigid_object_collection_view("tip_rack_with_tips")
        before, _ = _snapshot(view)
        rack_id, selected = view.object_id("Rack"), view.object_id("Tips__D6")
        relative_before = before[..., :3] - before[:, rack_id, None, :3]
        target = before[:1, selected : selected + 1].clone()
        target[..., 2] += 0.02
        ids = torch.tensor([0], device=env.device)
        view.write_child_pose_to_sim("Tips__D6", target, env_ids=ids)
        view.write_child_velocity_to_sim("Tips__D6", torch.zeros((1, 1, 6), device=env.device), env_ids=ids)
        _equal(_snapshot(view)[0][1], before[1])
        env.sim.step()
        env.scene.update(env.sim.get_physics_dt())
        after, _ = _snapshot(view)
        relative_after = after[..., :3] - after[:, rack_id, None, :3]
        assert torch.linalg.vector_norm(relative_after[0, selected] - relative_before[0, selected]) > 0.015
        siblings = [index for index in range(97) if index != selected]
        _equal(relative_after[0, siblings], relative_before[0, siblings], atol=1.0e-3)
        _equal(relative_after[1], relative_before[1], atol=1.0e-3)


def test_short_contact_drift_under_gravity(make_env):
    """Bound three-second displacement; this is not zero-jitter qualification."""
    with make_env(num_envs=1) as env:
        view = env.rigid_object_collection_view("tip_rack_with_tips")
        before, _ = _snapshot(view)
        rack_id = view.object_id("Rack")
        relative_before = before[..., :3] - before[:, rack_id, None, :3]
        _assert_no_retention_joints(env.sim.stage, "/World/envs/env_0")
        samples = []
        for step in range(720):
            env.sim.step()
            env.scene.update(env.sim.get_physics_dt())
            if step + 1 in (1, 30, 240, 720):
                pose, velocity = _snapshot(view)
                relative = pose[..., :3] - pose[:, rack_id, None, :3]
                drift = torch.linalg.vector_norm(relative - relative_before, dim=-1)
                samples.append({
                    "step": step + 1,
                    "relative_drift_m": drift.max().item(),
                    "max_speed_m_s": torch.linalg.vector_norm(velocity[..., :3], dim=-1).max().item(),
                })
        after, _ = _snapshot(view)
        relative_after = after[..., :3] - after[:, rack_id, None, :3]
        drift = torch.linalg.vector_norm(relative_after - relative_before, dim=-1).max().item()
        assert torch.isfinite(after).all()
        assert abs((after[0, rack_id, 2] - before[0, rack_id, 2]).item()) < 0.005
        assert drift < 0.0025, samples
        assert set(view.child_ids) == EXPECTED_IDS
        print(f"OT2_SHORT_CONTACT_DRIFT_PASS duration_s=3 relative_drift_m={drift:.6g}", flush=True)


def test_standalone_entrypoints_are_dynamic_rigid_bodies(native_runtime):
    from matterix_assets import labware

    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext

    sim = SimulationContext(SimulationCfg(dt=0.01, gravity=(0.0, 0.0, -9.81), device="cuda"))
    try:
        cfg = InteractiveSceneCfg(num_envs=1, env_spacing=2.0, replicate_physics=True)
        cfg.rack = labware.OT2_TIP_RACK_CFG(prim_path="{ENV_REGEX_NS}/StandaloneRack", pos=(0.0, 0.0, 0.2))
        cfg.tip = labware.OT2_PIPETTE_TIP_CFG(prim_path="{ENV_REGEX_NS}/StandaloneTip", pos=(0.2, 0.0, 0.2))
        scene = InteractiveScene(cfg)
        sim.reset()
        scene.update(sim.cfg.dt)
        _assert_dynamic_body(sim.stage, "/World/envs/env_0/StandaloneRack")
        _assert_dynamic_body(sim.stage, "/World/envs/env_0/StandaloneTip")
    finally:
        sim.clear_instance()


def test_reloading_preserves_ids_and_order(make_env):
    snapshots = []
    for _ in range(2):
        with make_env(num_envs=1) as env:
            view = env.rigid_object_collection_view("tip_rack_with_tips")
            snapshots.append((tuple(view.child_ids), tuple(view.collection.object_names)))
    manifest, runtime = snapshots[0]
    assert len(manifest) == 97
    assert set(manifest) == EXPECTED_IDS
    assert runtime == manifest
    assert snapshots[1] == snapshots[0]
