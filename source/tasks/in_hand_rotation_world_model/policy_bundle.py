# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Write the HX5 inference policies and their run-specific control settings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from . import REPO_ROOT
from .config import TASKS
from .config.task_spec import TaskSpec
from .env_cfg import make_env_cfg
from .hand import FIRMWARE_KP, LINK_NAMES
from .policy import load_actor


def sim2real_config(spec: TaskSpec, training_args: dict, kp: float) -> dict:
    cfg = make_env_cfg(spec, play=True)
    action = cfg.actions["finger_offset"]
    robot = cfg.scene.entities["robot"]
    joints = list(action.joint_names)
    fields = {
        "reference_joint_pos": len(joints),
        "reference_link_pos_palm_xyz": 3 * len(LINK_NAMES),
        "joint_pos_rel": len(joints),
        "joint_vel_rel": len(joints),
        "previous_action": len(joints),
    }
    return {
        "task": training_args["task"],
        "training_args": training_args,
        "step_dt": cfg.decimation * cfg.sim.mujoco.timestep,
        "physics_dt": cfg.sim.mujoco.timestep,
        "decimation": cfg.decimation,
        "policy_joints": joints,
        "default_joint_positions": robot.init_state.joint_pos,
        "default_joint_velocities": robot.init_state.joint_vel,
        "actuator": {"model": "XM335 BAM", "nominal_firmware_kp": FIRMWARE_KP,
                     "deployment_firmware_kp": kp, "nominal_voltage": robot.articulation.actuators[0].vin},
        "commands": {"reference": {"data": spec.data.relative_to(REPO_ROOT).as_posix(),
                                   "joint_key": "q", "link_key": "links", "link_order": list(LINK_NAMES)}},
        "observations": {"input": "observations", "terms_in_order": list(fields),
                         "widths": fields, "normalization": "embedded_in_policy"},
        "actions": {"output": "actions", "type": "filtered_joint_offset", "clip": [-1.0, 1.0],
                    "scale": action.scale, "alpha": action.alpha,
                    "target": "q_ref + filtered_offset"},
    }


def write_sim2real(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


@torch.inference_mode()
def export_run_policy(spec: TaskSpec, checkpoint: Path, run_dir: Path, *, kp=FIRMWARE_KP):
    """Export a deterministic, normalized actor. Validate both files before publishing."""
    import onnx
    from onnx.reference import ReferenceEvaluator

    args = json.loads((run_dir / "args.json").read_text())
    if TASKS.get(args.get("task")) != spec:
        raise ValueError(f"Training task in {run_dir}/args.json does not match the requested task")
    config = sim2real_config(spec, args, kp)
    config["checkpoint"] = checkpoint.name
    actor = load_actor(checkpoint)
    if (actor.obs_dim != sum(config["observations"]["widths"].values())
            or actor.act_dim != len(config["policy_joints"])):
        raise ValueError("Actor dimensions do not match the HX5 observation and joint layout")

    # Export only deterministic inference. The observation normalizer stays inside the graph.
    policy = torch.nn.Sequential(actor.norm, actor.net, torch.nn.Tanh()).eval()
    example = torch.zeros(1, actor.obs_dim)
    with TemporaryDirectory(dir=run_dir) as tmp:
        stage = Path(tmp)
        pt, graph = stage / "policy.pt", stage / "policy.onnx"
        torch.jit.trace(policy, example).save(str(pt))
        torch.onnx.export(policy, (example,), str(graph), dynamo=False, opset_version=18,
                          input_names=["observations"], output_names=["actions"],
                          dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}})
        model = onnx.load(graph)
        onnx.checker.check_model(model, full_check=True)
        engine, compiled = ReferenceEvaluator(model), torch.jit.load(str(pt))
        generator = torch.Generator().manual_seed(7)
        for batch in (1, 8):
            obs = torch.randn(batch, actor.obs_dim, generator=generator)
            expected = actor(obs)
            torch.testing.assert_close(compiled(obs), expected, rtol=1e-5, atol=1e-5)
            actual, = engine.run(["actions"], {"observations": obs.numpy()})
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)

        write_sim2real(stage / "sim2real.yaml", config)
        exported = run_dir / "exported"
        exported.mkdir(exist_ok=True)
        params = run_dir / "params"
        params.mkdir(exist_ok=True)
        for file in (pt, graph):
            file.replace(exported / file.name)
        (stage / "sim2real.yaml").replace(params / "sim2real.yaml")
    print(f"[HX5] Saved {exported}/policy.pt, policy.onnx and {params}/sim2real.yaml", flush=True)
