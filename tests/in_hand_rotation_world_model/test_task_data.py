import numpy as np
import pytest

from source.tasks.in_hand_rotation_world_model.config import TASKS

SPECS = list(TASKS.values())
needs_data = pytest.mark.skipif(not all((s.motion_dir / "recipe.json").is_file() for s in SPECS),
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
def test_reference_recipe_resolves_with_verified_clip_hashes(spec):
    import source.tasks.in_hand_rotation_world_model  # noqa: F401  # learner sources on sys.path
    from wuji_mjlab.tasks.pen_spin.tooling.recipe import resolve_recipe

    recipe = resolve_recipe(spec.motion_dir / "recipe.json", clips_root=spec.motion_dir / "clips",
                            verify_clip_hashes=True)
    (clip_set,) = recipe.clip_sets
    assert len(clip_set.clips) >= 1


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
    files = [*spec.start_states, spec.motion_dir / "meta.npz"]
    for path in files:
        with np.load(path) as data:
            for key in data.files:
                if data[key].dtype.kind in "US":
                    assert "/home/" not in str(data[key].tolist()), (path.name, key)


def test_missing_data_is_reported(tmp_path):
    from dataclasses import replace

    import source.tasks.in_hand_rotation_world_model  # noqa: F401  # learner sources on sys.path
    from source.tasks.in_hand_rotation_world_model.env_cfg import make_env_cfg

    spec = replace(SPECS[0], motion_dir=tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="task data missing"):
        make_env_cfg(spec)
