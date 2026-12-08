import numpy as np
import pytest

from source.tasks.in_hand_rotation_world_model.config import TASKS

SPECS = list(TASKS.values())
needs_data = pytest.mark.skipif(not all(s.reference.is_file() for s in SPECS),
                                reason="HX5 reference data is not distributed with the repository")
START_STATE_COLUMNS = {"q_hand": 20, "ball_pos": 3, "ball_quat": 4, "frame": 1}


def test_task_ids_follow_the_family_prefix():
    assert all(name.startswith("Cyclo-InHandRotationWorldModel-") for name in TASKS)


@pytest.mark.parametrize("spec", SPECS)
def test_hand_model_comes_from_the_robotis_hand_submodule(spec):
    assert spec.hand_xml.is_file(), "run: git submodule update --init third_party/robotis_hand"
    assert "third_party/robotis_hand" in spec.hand_xml.as_posix()


@needs_data
@pytest.mark.parametrize("spec", SPECS)
def test_reference_motion_has_the_loaded_arrays(spec):
    with np.load(spec.reference) as f:
        n = len(f["q"])
        assert n > 1
        assert f["q"].shape == (n, 20)
        assert f["ball"].shape == (n, 7)
        assert f["links"].shape == (n, 21, 3)
        assert float(f["dt"]) > 0 and float(f["loop_s"]) > 0


@needs_data
@pytest.mark.parametrize("spec", SPECS)
def test_start_states_have_the_loaded_columns(spec):
    for path in spec.start_states:
        with np.load(path) as states:
            n = len(states["q_hand"])
            assert n > 0
            for key, width in START_STATE_COLUMNS.items():
                assert states[key].reshape(n, -1).shape == (n, width), (path.name, key)


@needs_data
@pytest.mark.parametrize("spec", SPECS)
def test_task_data_has_no_local_paths(spec):
    files = [*spec.start_states, spec.reference]
    for path in files:
        with np.load(path) as data:
            for key in data.files:
                if data[key].dtype.kind in "US":
                    assert "/home/" not in str(data[key].tolist()), (path.name, key)


def test_missing_data_is_reported(tmp_path):
    from dataclasses import replace

    import source.tasks.in_hand_rotation_world_model  # noqa: F401  # learner sources on sys.path
    from source.tasks.in_hand_rotation_world_model.env_cfg import make_env_cfg

    spec = replace(SPECS[0], reference=tmp_path / "missing.npz")
    with pytest.raises(FileNotFoundError, match="task data missing"):
        make_env_cfg(spec)
