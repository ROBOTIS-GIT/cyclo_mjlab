import math

import numpy as np
import pytest

from source.tasks.in_hand_rotation_world_model.config import TASKS

SPECS = list(TASKS.values())
START_STATE_COLUMNS = {"q_hand": 20, "ball_pos": 3, "ball_quat": 4, "frame": 1}


def test_task_ids_follow_the_family_prefix():
    assert all(name.startswith("Cyclo-InHandRotationWorldModel-") for name in TASKS)


@pytest.mark.parametrize("spec", SPECS)
def test_hand_model_comes_from_the_robotis_hand_submodule(spec):
    assert spec.hand_xml.is_file(), "run: git submodule update --init third_party/robotis_hand"
    assert "third_party/robotis_hand" in spec.hand_xml.as_posix()


@pytest.mark.parametrize("spec", SPECS)
def test_task_data_is_in_the_repository(spec):
    assert spec.data.is_file(), spec.data


@pytest.mark.parametrize("spec", SPECS)
def test_reference_motion_has_the_loaded_arrays(spec):
    with np.load(spec.data) as f:
        n = len(f["q"])
        assert n > 1
        assert f["q"].shape == (n, 20)
        assert f["ball"].shape == (n, 7)
        assert f["links"].shape == (n, 21, 3)
        assert float(f["dt"]) > 0 and 0 <= int(f["loop_a"]) < int(f["loop_b"]) < n
        assert np.array_equal(f["q"][int(f["loop_a"])], f["q"][int(f["loop_b"])])  # the clip repeats exactly
        assert f["tip_offset"].shape == (5,) and (f["tip_offset"] > 0).all()
        assert f["spin_target"].shape == () and float(f["spin_target"]) != 0
        assert float(f["fps_in"]) > 0
        assert f["contact_target"].shape == (5,) and ((f["contact_target"] >= 0) & (f["contact_target"] <= 1)).all()


@pytest.mark.parametrize("spec", SPECS)
def test_start_states_have_the_loaded_columns(spec):
    with np.load(spec.data) as f:
        n = len(f["start_q_hand"])
        assert n > 0
        for key, width in START_STATE_COLUMNS.items():
            assert f[f"start_{key}"].reshape(n, -1).shape == (n, width), key


@pytest.mark.parametrize("spec", SPECS)
def test_task_data_has_no_local_paths(spec):
    with np.load(spec.data) as data:
        for key in data.files:
            if data[key].dtype.kind in "US":
                assert "/home/" not in str(data[key].tolist()), key


def test_missing_data_is_reported(tmp_path):
    from dataclasses import replace

    from source.tasks.in_hand_rotation_world_model.config.env_cfg import make_env_cfg

    spec = replace(SPECS[0], data=tmp_path / "missing.npz")
    with pytest.raises(FileNotFoundError, match="task data missing"):
        make_env_cfg(spec)


def test_policy_step_is_the_task_data_step():
    from source.tasks.in_hand_rotation_world_model.config.env_cfg import PHYS_DT, make_env_cfg

    cfg = make_env_cfg(SPECS[0])
    with np.load(SPECS[0].data) as f:
        assert cfg.decimation * PHYS_DT == pytest.approx(float(f["dt"]))
        assert cfg.rewards["contact"].params["tip_offset"] == pytest.approx(tuple(f["tip_offset"]))
        assert cfg.rewards["contact"].params["contact_target"] == pytest.approx(tuple(f["contact_target"]))
        assert cfg.actions["finger_offset"].alpha == pytest.approx(1 - math.exp(-2 * math.pi * 5.0 * float(f["dt"])))
        for term in ("spin", "overspeed", "steady"):
            assert cfg.rewards[term].params["target"] == pytest.approx(float(f["spin_target"]))


def test_spin_target_is_the_net_top_view_spin(tmp_path):
    from source.tasks.in_hand_rotation_world_model.reference.make_task_data import spin_target

    clockwise = np.tile([0.9, 0.0, 1.2], (10, 1))  # camera z points down: positive z is clockwise from above
    np.savez(tmp_path / "spin.npz", omega=np.r_[clockwise, -clockwise, clockwise])
    assert spin_target(tmp_path / "spin.npz") == pytest.approx(-0.5)
    np.savez(tmp_path / "cancel.npz", omega=np.r_[clockwise, -clockwise])
    with pytest.raises(SystemExit):
        spin_target(tmp_path / "cancel.npz")
    np.savez(tmp_path / "side.npz", omega=np.tile([0.5, 0.0, 0.1], (10, 1)))
    with pytest.raises(SystemExit):
        spin_target(tmp_path / "side.npz")
