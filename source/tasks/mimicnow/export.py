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

"""Motion-independent FP32 ONNX export of the MimicNow policy, in BlinkMimic's deployment contract."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from source.tasks.blinkmimic.config.sim2real import (
    export_sim2real_cfg,
    goal_fields,
    observation_config,
    observation_fields,
)
from source.tasks.blinkmimic.runtime import ROOT
from source.tasks.blinkmimic.export import FlatPolicy, metadata_fields, sha256
from source.utils.export_notices import write_software_notices

from .core import UPSTREAM_REVISION, networks
from .core.evaluate import load_policy


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("checkpoint_type") != "evaluation" or "architecture" not in checkpoint:
        raise ValueError(f"Expected a MimicNow policy checkpoint: {path}")
    if not all(torch.isfinite(value).all() for value in checkpoint["pi"].values()):
        raise ValueError(f"Nonfinite policy weights: {path}")
    return checkpoint


def write_sim2real(output_dir, hist, goal_frames, robot):
    """params/sim2real.yaml; the reference action prior is part of the policy graph."""
    return export_sim2real_cfg(output_dir, SimpleNamespace(hist=hist, goal_frames=goal_frames, pi_ref_skip=True), robot)


def contract(wrapper, checkpoint, robot):
    """Machine-readable feature and action contract, with no clip assets."""
    joints, architecture = robot.num_joints, checkpoint["architecture"]
    return {
        "schema": "cyclo.mimicnow.external_goal.v1",
        "deployment_schema": "cyclo.blinkmimic.csv.v1",
        "upstream": UPSTREAM_REVISION,
        "policy_source": checkpoint["policy_source"],
        "iteration": checkpoint["iteration"],
        "observation_config": observation_config(architecture["hist"], architecture["goal_frames"], joints),
        "observation_fields": metadata_fields(observation_fields(joints)),
        "goal_fields_per_future_frame": metadata_fields(goal_fields(joints)),
        "input": {"name": "observations", "dtype": "float32", "shape": ["batch", wrapper.input_size]},
        "output": {"name": "actions", "dtype": "float32", "shape": ["batch", joints],
                   "meaning": "final normalized action including the reference action prior"},
        "history_reset": "repeat initial observation hist times; previous action zero",
        "action": {"joint_order": list(robot.joint_names), "q0": robot.default_joint_pos_list(),
                   "scale": robot.action_scale_list(), "target": "q0 + action_scale * actions"},
        "includes_motion": False,
    }


def export_policy(checkpoint_path, output_dir, robot, *, overwrite=False):
    """Write exported/policy.onnx, params/sim2real.yaml, metadata.json and the software notices, on the CPU."""
    import onnx

    checkpoint, output_dir = load_checkpoint(checkpoint_path), Path(output_dir)
    networks.AMP_DTYPE = None
    wrapper = FlatPolicy(load_policy(checkpoint)).eval()
    metadata = contract(wrapper, checkpoint, robot)
    output_dir.mkdir(parents=True, exist_ok=overwrite)
    path = output_dir / "exported" / "policy.onnx"
    path.parent.mkdir(exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper, (torch.zeros(2, wrapper.input_size),), str(path), opset_version=18, dynamo=False,
            input_names=["observations"], output_names=["actions"],
            dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}},
        )
    model = onnx.load(path)
    # The legacy exporter leaves a symbolic action width; deployment accepts a dynamic batch only.
    model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = robot.num_joints
    onnx.helper.set_model_props(model, {"cyclo.policy_contract": json.dumps(metadata)})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    architecture = checkpoint["architecture"]
    write_sim2real(output_dir, architecture["hist"], architecture["goal_frames"], robot)
    metadata["onnx_sha256"] = sha256(path)
    metadata["software_notices"] = write_software_notices(
        output_dir,
        "Cyclo MJLab policy-only ONNX export\nCopyright 2026 ROBOTIS CO., LTD. (Apache-2.0)."
        "\nhttps://github.com/ROBOTIS-GIT/cyclo_mjlab\nPolicy architecture: MimicNow (Apache-2.0),"
        " https://github.com/wangyenjen/MimicNow, adapted to the K1.\nKeep this notice and licenses/ with the"
        " exported graph when redistributing the bundle.\nThese software notices do not establish redistribution"
        " rights for learned weights or training data.\n",
        {"Apache-2.0.txt": ROOT / "LICENSE", "MimicNow-Apache-2.0.txt": Path(__file__).with_name("LICENSE.mimicnow")},
    )
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def main(argv=None):
    from .config import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New export directory")
    args = parser.parse_args(argv)
    print(export_policy(args.checkpoint, args.output_dir, TASKS[args.task].robot_factory()))


if __name__ == "__main__":
    main()
