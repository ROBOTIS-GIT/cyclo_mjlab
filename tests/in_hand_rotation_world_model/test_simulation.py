"""CPU checks on a small play environment: firmware gain, deployment export contract."""

import numpy as np
import pytest
import torch
import yaml

from source.tasks.in_hand_rotation_world_model.config import TASKS

TASK = "Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001"
# Keys the real-hand deployment node reads from the exported file.
DEPLOY_KEYS = ("algo", "n_layers", "obs_mean", "obs_std", "obs_eps", "cmd", "loop_a", "loop_b", "s0", "q_default",
               "lo", "hi", "q_start", "ctrl_dt", "act_scale", "res_clip", "act_alpha", "vel_scale", "joint_names")


@pytest.fixture(scope="module")
def play_env():
    from mjlab.envs import ManagerBasedRlEnv

    from source.tasks.in_hand_rotation_world_model.play import make_play_cfg

    env = ManagerBasedRlEnv(make_play_cfg(TASKS[TASK], 2, 1.0, 0), device="cpu")
    yield env
    env.close()


def effective_kp(env):
    (actuator,) = env.scene["robot"].actuators
    return actuator.cfg.kp_fw * actuator.kp_scale


def test_sim2real_yaml_matches_hand_and_reference_action(play_env, tmp_path):
    from source.tasks.in_hand_rotation_world_model.config.hand import FIRMWARE_KP
    from source.tasks.in_hand_rotation_world_model.config.sim2real import sim2real_config, write_sim2real

    path = tmp_path / "params/sim2real.yaml"
    write_sim2real(path, sim2real_config(TASKS[TASK], {"task": TASK}, kp=300.0))
    config = yaml.safe_load(path.read_text())
    robot = play_env.scene["robot"]
    action = play_env.action_manager.get_term("finger_offset")
    joints = list(action.cfg.joint_names)
    assert config["policy_joints"] == list(config["joint_properties"]) == joints
    assert config["step_dt"] == pytest.approx(play_env.step_dt)
    for name, index in zip(joints, action.joint_ids.tolist(), strict=True):
        prop = config["joint_properties"][name]
        assert prop["default_position"] == pytest.approx(robot.data.default_joint_pos[0, index].item())
        assert prop["default_velocity"] == pytest.approx(robot.data.default_joint_vel[0, index].item())
        assert prop["position_limit"] == pytest.approx(robot.data.joint_pos_limits[0, index].tolist())
        assert prop["stiffness"] is None and prop["damping"] is None

    actuator = config["hx5"]["actuator"]
    assert actuator["nominal_firmware_kp"] == FIRMWARE_KP
    assert actuator["deployment_firmware_kp"] == 300.0
    assert actuator["nominal_voltage"] == robot.actuators[0].cfg.vin

    settings = config["actions"]["joint_pos"]
    assert settings["offset"] == "reference_joint_pos"
    action_filter = config["hx5"]["action_filter"]
    reference = play_env.command_manager.get_term("reference").q_ref
    action.reset()
    offset = torch.full_like(reference, action_filter["initial_offset"])
    scale = torch.tensor(settings["scale"])
    assert scale.shape == (len(joints),)
    for value in (2.0, -0.5):
        raw = torch.full_like(reference, value)
        offset = offset.lerp(scale * raw.clamp(*settings["clip"]), action_filter["alpha"])
        action.process_actions(raw)
        torch.testing.assert_close(reference + offset, action.target)
    action.reset()


def test_actuator_starts_at_the_training_firmware_gain(play_env):
    from source.tasks.in_hand_rotation_world_model.config.hand import FIRMWARE_KP

    play_env.reset()
    assert torch.equal(effective_kp(play_env), torch.full((2, 1), FIRMWARE_KP))


def test_play_gain_override(play_env):
    from source.tasks.in_hand_rotation_world_model.config.hand import FIRMWARE_KP
    from source.tasks.in_hand_rotation_world_model.play import set_kp

    set_kp(play_env, 300.0)
    assert torch.equal(effective_kp(play_env), torch.full((2, 1), 300.0))
    set_kp(play_env, FIRMWARE_KP)


def test_numpy_policy_matches_the_actor():
    from source.tasks.in_hand_rotation_world_model.training.networks import Actor
    from source.tasks.in_hand_rotation_world_model.training.policy import NumpyPolicy

    torch.manual_seed(0)
    actor = Actor(143, 20, hidden=(32, 32)).eval()
    x = torch.randn(5, 143)
    with torch.no_grad():
        expected = actor(x).numpy()
    assert np.allclose(NumpyPolicy(actor)(x.numpy().astype(np.float64)), expected, atol=1e-5)


def test_export_writes_the_deployment_contract(tmp_path):
    from source.tasks.in_hand_rotation_world_model.training.networks import Actor
    from source.tasks.in_hand_rotation_world_model.export import DEPLOY_FORMAT, export

    torch.manual_seed(0)
    checkpoint = tmp_path / "actor.pt"
    torch.save(Actor(143, 20, hidden=(32, 32)).checkpoint(), checkpoint)
    out = tmp_path / "deploy.npz"
    export(TASKS[TASK], checkpoint, out, kp=400.0, check_s=0.2, video_s=0, start=(0, 0))

    with np.load(out) as dep:
        assert set(DEPLOY_KEYS) <= set(dep.files)
        assert str(dep["algo"]) == DEPLOY_FORMAT
        n_layers = int(dep["n_layers"])
        assert all(f"W{i}" in dep.files and f"B{i}" in dep.files for i in range(n_layers))
        assert dep["W0"].shape[1] == dep["obs_mean"].shape[0] == 143
        assert len(dep["joint_names"]) == len(dep["q_default"]) == 20
        assert dep["cmd"].shape[1] == 83
        for key in dep.files:
            if dep[key].dtype.kind in "US":
                assert not str(dep[key].tolist()).startswith("/"), key
