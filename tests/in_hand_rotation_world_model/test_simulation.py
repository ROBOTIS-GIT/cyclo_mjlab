"""CPU checks on a small play environment: firmware gain, deployment export contract."""

import numpy as np
import pytest
import torch

from source.tasks.in_hand_rotation_world_model.config import TASKS

TASK = "Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001"
pytestmark = pytest.mark.skipif(not (TASKS[TASK].motion_dir / "recipe.json").is_file(),
                                reason="HX5 reference data is not distributed with the repository")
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


def test_actuator_starts_at_the_training_firmware_gain(play_env):
    from source.tasks.in_hand_rotation_world_model.hand import FIRMWARE_KP

    play_env.reset()
    assert torch.equal(effective_kp(play_env), torch.full((2, 1), FIRMWARE_KP))


def test_play_gain_override(play_env):
    from source.tasks.in_hand_rotation_world_model.hand import FIRMWARE_KP
    from source.tasks.in_hand_rotation_world_model.play import set_kp

    set_kp(play_env, 300.0)
    assert torch.equal(effective_kp(play_env), torch.full((2, 1), 300.0))
    set_kp(play_env, FIRMWARE_KP)


def test_numpy_policy_matches_the_actor():
    from in_hand_rotation_mjlab.world_model.policy import Actor

    from source.tasks.in_hand_rotation_world_model.policy import NumpyPolicy

    torch.manual_seed(0)
    actor = Actor(149, 20, hidden=(32, 32)).eval()
    x = torch.randn(5, 149)
    with torch.no_grad():
        expected = actor(x).numpy()
    assert np.allclose(NumpyPolicy(actor)(x.numpy().astype(np.float64)), expected, atol=1e-5)


def test_export_writes_the_deployment_contract(tmp_path):
    from in_hand_rotation_mjlab.world_model.policy import Actor

    from source.tasks.in_hand_rotation_world_model.export import DEPLOY_FORMAT, export

    torch.manual_seed(0)
    checkpoint = tmp_path / "actor.pt"
    torch.save(Actor(149, 20, hidden=(32, 32)).checkpoint(), checkpoint)
    out = tmp_path / "deploy.npz"
    export(TASKS[TASK], checkpoint, out, kp=400.0, check_s=0.2, video_s=0, start=(0, 0))

    with np.load(out) as dep:
        assert set(DEPLOY_KEYS) <= set(dep.files)
        assert str(dep["algo"]) == DEPLOY_FORMAT
        n_layers = int(dep["n_layers"])
        assert all(f"W{i}" in dep.files and f"B{i}" in dep.files for i in range(n_layers))
        assert dep["W0"].shape[1] == dep["obs_mean"].shape[0] == 149
        assert len(dep["joint_names"]) == len(dep["q_default"]) == 20
        assert dep["cmd"].shape[1] == 89
        for key in dep.files:
            if dep[key].dtype.kind in "US":
                assert not str(dep[key].tolist()).startswith("/"), key
