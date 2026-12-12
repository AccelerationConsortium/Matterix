# Copyright (c) 2022-2026, The Matterix Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the configured reset event without starting Isaac Sim."""

from __future__ import annotations

import importlib.util
import sys
import torch
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def configured_reset(monkeypatch):
    """Load the real event binding with Isaac's other asset resets stubbed."""
    modules = {}
    for name in (
        "isaaclab",
        "isaaclab.envs",
        "isaaclab.envs.mdp",
        "isaaclab.managers",
        "isaaclab.managers.recorder_manager",
        "isaaclab.utils",
        "matterix",
        "matterix.envs",
        "matterix.envs.mdp",
    ):
        module = types.ModuleType(name)
        module.__path__ = []
        modules[name] = module
        monkeypatch.setitem(sys.modules, name, module)
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(modules[parent], child, module)
    upstream = Mock()
    modules["isaaclab.envs.mdp"].reset_scene_to_default = upstream
    modules["isaaclab.managers"].EventTermCfg = SimpleNamespace
    recorder = modules["isaaclab.managers.recorder_manager"]
    recorder.RecorderManagerBaseCfg = type("RecorderManagerBaseCfg", (), {})
    recorder.RecorderTerm = type("RecorderTerm", (), {})
    recorder.RecorderTermCfg = type("RecorderTermCfg", (), {})
    modules["isaaclab.utils"].configclass = lambda cls: cls
    root = Path(__file__).parents[1] / "matterix"

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, root / relative)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    load("matterix.envs.mdp.events", "envs/mdp/events.py")
    cfg = load("reset_config_under_test", "managers/manager_cfgs/manager_base_cfgs.py")
    return cfg.DefaultEventManagerCfg.reset_scene_to_default.func, upstream


class Collection:
    """Tensor-backed stand-in for the native indexed PhysX writes."""

    def __init__(self, proxy):
        pose = torch.zeros((3, 2, 7))
        pose[:, 0, :3] = torch.tensor([0.2, 0.3, 0.4])
        pose[:, 1, :3] = torch.tensor([0.5, 0.6, 0.7])
        pose[..., 6] = 1.0
        velocity = torch.zeros((3, 2, 6))
        velocity[:, 1, 0] = 0.1
        self.defaults = (pose, velocity)
        wrap = (lambda value: SimpleNamespace(torch=value)) if proxy else (lambda value: value)
        self.data = SimpleNamespace(default_body_pose=wrap(pose), default_body_vel=wrap(velocity))
        self.pose = torch.full_like(pose, 42.0)
        self.velocity = torch.full_like(velocity, 17.0)

    def write_body_pose_to_sim_index(self, *, body_poses, env_ids):
        self.pose[env_ids] = body_poses

    def write_body_velocity_to_sim_index(self, *, body_velocities, env_ids):
        self.velocity[env_ids] = body_velocities


@pytest.mark.parametrize("selected", [[0, 1, 2], [1], [0, 2]])
@pytest.mark.parametrize("proxy", [False, True])
def test_configured_reset_restores_collection_state_only_in_selected_envs(configured_reset, selected, proxy):
    reset, upstream = configured_reset
    collection = Collection(proxy)
    origins = torch.tensor([[2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [-2.5, 0.0, 0.0]])
    env = SimpleNamespace(scene=SimpleNamespace(rigid_object_collections={"rack": collection}, env_origins=origins))
    env_ids = torch.tensor(selected)
    default_pose, default_velocity = (value.clone() for value in collection.defaults)
    expected_pose, expected_velocity = collection.pose.clone(), collection.velocity.clone()
    expected_pose[env_ids] = default_pose[env_ids]
    expected_pose[env_ids, :, :3] += origins[env_ids, None, :]
    expected_velocity[env_ids] = default_velocity[env_ids]

    reset(env, env_ids, reset_joint_targets=True)

    upstream.assert_called_once_with(env, env_ids, reset_joint_targets=True)
    torch.testing.assert_close(collection.pose, expected_pose)
    torch.testing.assert_close(collection.velocity, expected_velocity)
    torch.testing.assert_close(collection.defaults[0], default_pose)
    torch.testing.assert_close(collection.defaults[1], default_velocity)


def test_configured_reset_preserves_upstream_behavior_without_collections(configured_reset):
    reset, upstream = configured_reset
    env = SimpleNamespace(scene=SimpleNamespace(rigid_object_collections={}))
    env_ids = torch.tensor([0])
    reset(env, env_ids, reset_joint_targets=True)
    upstream.assert_called_once_with(env, env_ids, reset_joint_targets=True)
