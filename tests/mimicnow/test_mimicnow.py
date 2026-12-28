# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Eunsung Kim

"""CPU checks of the MimicNow tasks: robot constants, kinematics, deployment contract, symmetry, simulator, export."""

import json
import sys
import types

import mujoco
import numpy as np
import pytest
import torch
import yaml

from scripts.reinforcement_learning import cli
from source.tasks.blinkmimic.runtime import prepare as prepare_blinkmimic
from source.tasks.mimicnow import export, prepare
from source.tasks.mimicnow.config import TASKS
from source.tasks.mimicnow.core import gap_nets, robot as constants
from source.tasks.mimicnow.core.kinematics import Kinematics
from source.tasks.mimicnow.core.library import write_states
from source.tasks.mimicnow.core.mdp import MDP, OBS_DIM, XI_DIM
from source.tasks.mimicnow.core.motion import MotionLib, goal_dim
from source.tasks.mimicnow.core.networks import Policy
from source.tasks.mimicnow.core.robot import JOINT_NAMES, NUM_J, action_scale, default_joint_pos_list
from source.tasks.mimicnow.core.rotations import mat_to_quat
from source.tasks.mimicnow.core.self_collision import LegGapNet

prepare_blinkmimic()
REV3 = "Cyclo-MimicNow-K1-Rev3-001"


@pytest.fixture(scope="module")
def robot():
    return TASKS[REV3].robot_factory()


@pytest.fixture(scope="module")
def library(robot, tmp_path_factory):
    output = tmp_path_factory.mktemp("library")
    write_states(TASKS[REV3].motion_paths, output, prepare.clip_loader(robot))
    return MotionLib(output, Kinematics("cpu", robot.mjcf_path), "cpu")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    policy = Policy(OBS_DIM, goal_dim(10), hidden=(64, 32), action_prior="reference_pd", action_prior_rho=0.25)
    policy.set_symmetric()
    for norm in (policy.obs_norm, policy.goal_norm):  # one-sided statistics: symmetry must not depend on them
        norm.mean.normal_(), norm.var.uniform_(0.5, 2)
    torch.nn.init.normal_(policy.dec[-1].weight, std=0.1)
    path = tmp_path_factory.mktemp("run") / "final.pt"
    torch.save({
        "checkpoint_type": "evaluation", "format_version": 1, "policy_source": "live", "pi": policy.state_dict(),
        "args": {"hist": 10, "goal_frames": 10, "start_gap": 0.01}, "iteration": 1,
        "architecture": {"policy_hidden": [64, 32], "hist": 10, "goal_frames": 10, "action_prior": "reference_pd",
                         "action_prior_rho": 0.25},
    }, path)
    return path


@pytest.mark.parametrize("revision", [1, 2, 3])
def test_revision_uses_its_own_model_and_the_shared_policy_constants(revision):
    task = TASKS[f"Cyclo-MimicNow-K1-Rev{revision}-001"]
    robot = task.robot_factory()
    assert all(path.is_file() and f"K1_rev{revision}" in path.parts for path in task.motion_paths)
    assert robot.robot_cfg().spec_fn().modelname == mujoco.MjModel.from_xml_path(robot.mjcf_path).names[1:].split(b"\0")[0].decode() \
        or robot.name in robot.robot_cfg().spec_fn().modelname
    assert list(robot.joint_names) == JOINT_NAMES
    assert robot.action_scale_list() == pytest.approx([action_scale(n) for n in JOINT_NAMES])
    assert robot.default_joint_pos_list() == pytest.approx(default_joint_pos_list())
    from source.tasks.blinkmimic.config.sim2real import joint_properties

    for name, joint in joint_properties(robot).items():
        _, armature = constants.motor_of(name)
        assert joint["stiffness"] == pytest.approx(constants._kp(armature))
        assert joint["damping"] == pytest.approx(constants._kd(armature))
        assert joint["default_position"] == pytest.approx(default_joint_pos_list()[JOINT_NAMES.index(name)])


@pytest.mark.parametrize("action", ["train", "play"])
def test_dispatch(action, monkeypatch):
    calls = []
    module = types.ModuleType("source.tasks.mimicnow.cli")
    module.main = lambda *args: calls.append(args)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(cli, "require_runtime", lambda: None)
    assert cli.route_command(action, ["--algorithm", "mimicnow", REV3, "--num-envs", "8"]) is None
    assert calls == [(action, [REV3, "--num-envs", "8"])]


@pytest.mark.parametrize("arguments", [["--no-such-option", "1"], ["--motion_dir", "x"], ["--checkpoint", "x.pt"]])
def test_training_rejects_unsupported_options_before_preparing(arguments, monkeypatch):
    from source.tasks.mimicnow import cli as mimicnow_cli

    monkeypatch.setattr(mimicnow_cli, "prepare_library", lambda *_: pytest.fail("prepared a library"))
    with pytest.raises(SystemExit) as error:
        mimicnow_cli.main("train", [REV3, *arguments])
    assert error.value.code == 2


def test_play_selects_the_latest_saved_policy(tmp_path):
    from source.tasks.mimicnow.cli import latest_checkpoint

    for name, files in (("2026-01-01_00-00-00", ["final.pt"]), ("2026-01-02_00-00-00", ["at_0300s.pt", "at_0600s.pt", "at_0600s_live.pt"]),
                        ("2026-01-03_00-00-00", [])):
        (tmp_path / name).mkdir()
        for file in files:
            (tmp_path / name / file).touch()
    assert latest_checkpoint(tmp_path) == tmp_path / "2026-01-02_00-00-00/at_0600s.pt"
    (tmp_path / "2026-01-02_00-00-00/final.pt").touch()
    assert latest_checkpoint(tmp_path).name == "final.pt"


def test_library_is_built_once_and_a_failed_build_leaves_nothing(robot, tmp_path, monkeypatch):
    builds = []

    def fail(*_):
        raise RuntimeError("fit")

    monkeypatch.setattr(gap_nets, "fit", fail)
    with pytest.raises(RuntimeError, match="fit"):
        prepare.prepare_library(TASKS[REV3].motion_paths, robot, tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(gap_nets, "fit", lambda q, *_: builds.append(q.shape))
    first = prepare.prepare_library(TASKS[REV3].motion_paths, robot, tmp_path)
    assert prepare.prepare_library(TASKS[REV3].motion_paths, robot, tmp_path) == first
    states = np.load(first / "states.npy")
    assert builds == [(len(states), NUM_J)]
    assert json.loads((first / "library.json").read_text())["num_frames"] == len(states)
    other = prepare.prepare_library(TASKS[REV3].motion_paths[:1], robot, tmp_path)
    assert other != first


def test_kinematics_match_mujoco(robot, library):
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    data = mujoco.MjData(model)
    frames = torch.linspace(0, library.num_frames - 1, 40).long()
    state = library.ref_state(frames)
    position, rotation, _, _ = library.kin.forward(*state, all_bodies=True)
    for k in range(len(frames)):
        data.qpos[:7] = torch.cat((state[0][k], mat_to_quat(state[1][k])))
        for j, name in enumerate(JOINT_NAMES):
            data.qpos[model.joint(name).qposadr[0]] = state[4][k, j]
        mujoco.mj_kinematics(model, data)
        for i, body in enumerate(library.kin.body_names):
            assert np.abs(data.body(body).xpos - position[k, i].numpy()).max() < 1e-4
            assert np.abs(data.body(body).xmat.reshape(3, 3) - rotation[k, i].numpy()).max() < 1e-4


def test_policy_input_is_blinkmimics_deployment_contract(robot, library):
    """Same observation and goal, value by value, as the sim2real schema computes them."""
    from blinkmimic.dr import XiLayout
    from blinkmimic.kinematics import Kinematics as BlinkKinematics
    from blinkmimic.mdp import MDP as BlinkMDP
    from source.tasks.blinkmimic.reference.motion import ExactMotionLib, load_exact

    rows = [{"song": p.stem, "derived": str(p), "frames": len(load_exact(p, robot.joint_names, mjcf_path=robot.mjcf_path)[0])}
            for p in TASKS[REV3].motion_paths]
    kinematics = BlinkKinematics(robot, "cpu")
    motion = ExactMotionLib({"clips": rows}, robot, kinematics, "cpu", cache_bodies=False)
    default = torch.tensor(default_joint_pos_list())
    layout = XiLayout(robot, "cpu")
    assert layout.dim == XI_DIM
    blink = BlinkMDP(kinematics, motion, default, layout.dim, robot.sensing)
    ours = MDP(library.kin, library, default)
    torch.manual_seed(0)
    frames = torch.randint(0, library.num_frames, (64,))
    state = library.ref_state(torch.randint(0, library.num_frames, (64,)))
    action, context = torch.randn(64, NUM_J), torch.zeros(64, XI_DIM)
    torch.testing.assert_close(ours.obs(state, action, context, frames), blink.obs(state, action, context, frames))
    torch.testing.assert_close(library.goal(frames, 10), motion.goal(frames, 10))


def test_policy_is_left_right_symmetric(checkpoint):
    policy = export.load_policy(export.load_checkpoint(checkpoint))
    history, goal = torch.randn(32, 10, OBS_DIM), torch.randn(32, goal_dim(10))
    with torch.no_grad():
        action = policy(history, goal)
        mirrored = policy(history[..., policy.m_obs_perm] * policy.m_obs_sign, goal[..., policy.m_goal_perm] * policy.m_goal_sign)
    swapped = action[..., policy.m_act_perm] * policy.m_act_sign
    assert (swapped - action).abs().max() > 0.1
    torch.testing.assert_close(mirrored, swapped, atol=1e-3, rtol=1e-3)


def test_gap_networks_learn_the_exact_distances(robot, library, tmp_path):
    model = mujoco.MjModel.from_xml_path(robot.mjcf_path)
    names = {frozenset((model.body(a).name, model.body(b).name)) for a, b in gap_nets.collision_pairs(model)[0]}
    assert frozenset(("left_ankle_roll_link", "right_ankle_roll_link")) in names
    assert frozenset(("left_knee_link", "left_hip_yaw_link")) not in names  # parent and child never collide
    limits = library.kin.q_lo, library.kin.q_hi
    gap_nets.fit(library.q.numpy(), limits, robot.mjcf_path, tmp_path, samples=20_000, steps=300, workers=2)
    saved = torch.load(tmp_path / "body_gap_net.pt", weights_only=True)
    assert saved["n_pairs"] == len(saved["pair_names"]) > 0
    net = LegGapNet()
    net.load_state_dict(torch.load(tmp_path / "leg_gap_net.pt", weights_only=True)["state"])
    q = library.q[:16, gap_nets.LEG_JOINTS].clone().requires_grad_(True)
    gap = net(q)
    value, gradient = net.value_and_grad(q)
    torch.testing.assert_close(value, gap)
    torch.testing.assert_close(gradient, torch.autograd.grad(gap.sum(), q)[0], atol=1e-5, rtol=1e-3)


def test_simulator_writes_only_the_selected_robots(robot, library):
    from source.tasks.mimicnow.simulator import simulator_class

    mdp = MDP(library.kin, library, torch.tensor(default_joint_pos_list()))
    env = simulator_class(robot)(3, library, mdp, "cpu", eval_mode=True)
    before = env.state()
    target = library.ref_state(torch.tensor([200]))
    env.write_state(torch.tensor([1]), *target)
    for old, new, value in zip(before, env.state(), target, strict=True):
        torch.testing.assert_close(new[1], value[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(new[[0, 2]], old[[0, 2]])
    env.xi[:, 0] = torch.tensor([0.4, 0.8, 1.2])
    env.xi[2, -3:] = 0.03
    env.apply_physics()
    friction = env.sim.model.geom_friction[:, env.robot.indexing.geom_ids, 0]
    torch.testing.assert_close(friction, env.xi[:, :1].expand_as(friction))
    com = env.sim.model.body_ipos[:, env._com_body]
    torch.testing.assert_close(com[2] - com[0], torch.full((3,), 0.03))
    out = env.step(torch.zeros(3, NUM_J))
    assert torch.isfinite(out["s1"]).all() and torch.isfinite(out["r"]).all()
    assert (out["s1"] != out["s"]).any(1).all()


def test_export_matches_the_policy_for_any_batch(robot, checkpoint, tmp_path):
    from onnx.reference import ReferenceEvaluator

    output = tmp_path / "export"
    path = export.export_policy(checkpoint, output, robot)
    policy = export.FlatPolicy(export.load_policy(export.load_checkpoint(checkpoint)))
    session = ReferenceEvaluator(str(path))
    for batch in (1, 3):
        x = torch.randn(batch, policy.input_size)
        with torch.no_grad():
            np.testing.assert_allclose(session.run(None, {"observations": x.numpy()})[0], policy(x).numpy(), atol=2e-3)
    settings = yaml.safe_load((output / "params/sim2real.yaml").read_text())
    assert settings["observations"]["blinkmimic"]["schema"] == "cyclo.blinkmimic.csv.v1"
    assert settings["observations"]["blinkmimic"]["reference_skip_in_onnx"] is True
    assert settings["policy_joints"] == JOINT_NAMES
    assert (output / "licenses/MimicNow-Apache-2.0.txt").is_file()
    with pytest.raises(FileExistsError):
        export.export_policy(checkpoint, output, robot)


def test_export_rejects_other_checkpoints(tmp_path):
    torch.save({"args": {}, "pi": {}}, tmp_path / "last.pt")
    with pytest.raises(ValueError, match="MimicNow policy checkpoint"):
        export.load_checkpoint(tmp_path / "last.pt")
