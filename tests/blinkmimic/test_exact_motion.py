# ruff: noqa: E402  # Bootstrap the vendored namespace before source imports.
"""Portable exact-state library tests using synthetic references, no private data."""

import json
import shutil

import numpy as np
import pytest
import torch

from source.tasks.blinkmimic.runtime import prepare

prepare()
from blinkmimic.kinematics import Kinematics

from source.tasks.blinkmimic.reference.motion import (
    ExactMotionLib,
    digest,
    load_exact,
    verify_manifest,
)
from source.tasks.blinkmimic.prepare import prepare_library
from source.tasks.blinkmimic.config.k1_rev1.robot_spec import make_robot


def reference(path, names, frames=4, reverse=False, **changes):
    q = np.tile(np.arange(len(names), dtype=np.float32), (frames, 1)) * 0.001
    data = dict(
        fps=np.array(50),
        joint_names=np.array(names),
        backend=np.array("mujoco"),
        quaternion_order=np.array("wxyz"),
        velocity_frame=np.array("world"),
        velocity_point=np.array("link_origin"),
        root_pos_w=np.zeros((frames, 3)),
        root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
        root_lin_vel_w=np.tile([0.7, 0.1, -0.2], (frames, 1)),
        root_ang_vel_w=np.tile([0.1, -0.2, 0.3], (frames, 1)),
        joint_pos=q,
        joint_vel=q + 0.2,
    )
    if reverse:
        data.update(
            joint_names=np.array(names[::-1]),
            joint_pos=q[:, ::-1],
            joint_vel=(q + 0.2)[:, ::-1],
        )
    data.update(changes)
    np.savez(path, **data)
    return data


def test_body_state_requires_explicit_model(tmp_path):
    path = tmp_path / "motion.npz"
    np.savez(path, body_pos_w=np.zeros((1, 1, 3)))
    with pytest.raises(ValueError, match="mjcf_path"):
        load_exact(path, [])


def test_checkpoint_bins_match_terminal_frame_reset_fix(tmp_path):
    from source.tasks.blinkmimic.training.checkpoint.sampler import clip_bins, sampler_clips, transfer_sampler

    robot = make_robot()
    files = []
    for frames in (301, 302, 351):
        path = tmp_path / f"clip_{frames}.npz"
        reference(path, robot.joint_names, frames=frames)
        files.append(path)
    directory = tmp_path / "motions"
    prepare_library(files, directory, robot.joint_names)
    motion = ExactMotionLib.from_dir(directory, robot, Kinematics(robot, "cpu"), "cpu")
    clips = sampler_clips(directory)
    layout = clip_bins(clips)
    assert [len(row[2]) for row in layout.values()] == [6, 7, 7]
    for index, row in enumerate(layout.values()):
        assert list(row[2]) == (motion.bin_clip == index).nonzero().flatten().tolist()
    values = torch.arange(motion.num_bins, dtype=torch.float32)
    control = {"env_bins": {name: values.clone() for name in ("bin_G", "bin_fail", "bin_w_avg")}}
    restored = transfer_sampler(control, clips, clips[::-1], {})
    assert restored["env_bins"]["bin_G"].tolist() == list(range(13, 20)) + list(range(6, 13)) + list(range(6))


@pytest.mark.parametrize("calibrated_contact", [False, True])
def test_optional_body_cache_preserves_rewards_features_and_gradients(tmp_path, calibrated_contact):
    from blinkmimic.mdp import MDP

    robot = make_robot()
    kin = Kinematics(robot, "cpu")
    files = [tmp_path / "a.npz", tmp_path / "b.npz"]
    for index, path in enumerate(files):
        reference(path, robot.joint_names, frames=4 + index)
    library = tmp_path / "motions"
    prepare_library(files, library, robot.joint_names)
    cached = ExactMotionLib.from_dir(library, robot, kin, "cpu")
    uncached = ExactMotionLib.from_dir(library, robot, kin, "cpu", cache_bodies=False)
    assert cached.body_cached and not uncached.body_cached
    assert all(not hasattr(uncached, name) for name in ("body_p", "body_R", "body_v", "body_w"))
    frames = torch.tensor([0, 3, 4, 8, 4])
    for actual, expected in zip(uncached.body_state(frames), cached.body_state(frames)):
        torch.testing.assert_close(actual, expected)
    feet = [robot.tracked_bodies.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
    if calibrated_contact:
        uncached.fk_chunk = 2  # Include partial chunks and clip boundaries.
        cached.set_ref_contact(feet)
        uncached.set_ref_contact(feet)
        torch.testing.assert_close(uncached.ref_contact, cached.ref_contact)
    results = []
    for motion in (cached, uncached):
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), robot.num_joints + 1)
        mdp.feet = feet
        state = tuple(value.clone().requires_grad_() for value in motion.ref_state(frames))
        action = torch.zeros(len(frames), robot.num_joints)
        reward = mdp.reward(state, frames, action, action, w_contact=0.25)
        features = mdp.critic_features(state, frames, torch.zeros(len(frames), mdp.xi_dim))
        gradients = torch.autograd.grad(reward.sum() + features.sum(), state)
        results.append((reward.detach(), features.detach(), *gradients))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected)


def test_preparation_and_relocation_preserve_order_states_and_boundaries(tmp_path):
    robot = make_robot()
    a, b = tmp_path / "second.npz", tmp_path / "first.npz"
    original = reference(a, robot.joint_names, reverse=True)
    reference(b, robot.joint_names, frames=7)
    library = tmp_path / "library"
    prepare_library([a, b], library, robot.joint_names)
    saved = json.loads((library / "manifest.json").read_text())
    assert [r["song"] for r in saved["clips"]] == ["second", "first"]
    assert saved["clips"][0]["derived"] == "0000_second.npz"
    assert digest(library / "0000_second.npz") == digest(a)
    with pytest.raises(FileExistsError):
        prepare_library([a, b], library, robot.joint_names)
    relocated = tmp_path / "relocated"
    shutil.move(library, relocated)
    a.unlink()
    b.unlink()  # Source files are not needed for the portable derived library.
    motion = ExactMotionLib.from_dir(relocated, robot, Kinematics(robot, "cpu"), "cpu")
    assert motion.names == ["second", "first"] and motion.num_frames == 11
    assert motion.clip_start.tolist() == [0, 4]
    assert motion.clip_end.tolist() == [3, 10]
    np.testing.assert_array_equal(motion.q[:4].numpy(), original["joint_pos"][:, ::-1])
    np.testing.assert_array_equal(
        motion.root_v[:4].numpy(), original["root_lin_vel_w"].astype(np.float32)
    )
    assert motion.future_frames(torch.tensor([2, 3, 9, 10]), 2).tolist() == [
        [3, 3],
        [3, 3],
        [10, 10],
        [10, 10],
    ]
    with pytest.raises(FileNotFoundError):
        verify_manifest(relocated / "manifest.json", verify_sources=True)


@pytest.mark.parametrize("value", [1e100, float("inf"), float("nan"), 1 + 1j])
def test_rejects_values_invalid_in_float32(tmp_path, value):
    names = [f"joint_{i}" for i in range(23)]
    path = tmp_path / "invalid.npz"
    reference(path, names, joint_pos=np.full((4, 23), value))
    with pytest.raises(ValueError, match="Invalid"):
        load_exact(path, names)


def test_empty_manifest_duplicate_identity_and_changed_bytes_rejected(tmp_path):
    names = [f"joint_{i}" for i in range(23)]
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    reference(a, names)
    reference(b, names)
    out = tmp_path / "data"
    path = prepare_library([a, b], out, names)
    data = json.loads(path.read_text())
    path.write_text(json.dumps({"clips": []}))
    with pytest.raises(ValueError, match="nonempty"):
        verify_manifest(path)
    data["clips"][1]["song"] = "a"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Duplicate clip identifier"):
        verify_manifest(path)
    data["clips"][1]["song"] = "b"
    path.write_text(json.dumps(data))
    (out / data["clips"][0]["derived"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_manifest(path)


def test_extra_npz_and_incorrect_frame_count_rejected(tmp_path):
    robot = make_robot()
    p = tmp_path / "a.npz"
    reference(p, robot.joint_names)
    out = tmp_path / "data"
    path = prepare_library([p], out, robot.joint_names)
    extra = out / "extra.npz"
    extra.write_bytes(p.read_bytes())
    with pytest.raises(ValueError, match="exactly match"):
        ExactMotionLib.from_dir(out, robot, Kinematics(robot, "cpu"), "cpu")
    extra.unlink()
    data = json.loads(path.read_text())
    data["clips"][0]["frames"] = 5
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="frame lengths"):
        ExactMotionLib.from_dir(out, robot, Kinematics(robot, "cpu"), "cpu")
