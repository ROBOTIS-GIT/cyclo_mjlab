# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Run-specific control settings of the HX5 inference policies."""

from pathlib import Path

import yaml
from mjlab.entity import Entity
from mjlab.utils.string import resolve_expr

from .. import REPO_ROOT
from .task_spec import TaskSpec
from .env_cfg import make_env_cfg
from .hand import FIRMWARE_KP, LINK_NAMES


def sim2real_config(spec: TaskSpec, training_args: dict, kp: float) -> dict:
    cfg = make_env_cfg(spec, play=True)
    action = cfg.actions["finger_offset"]
    robot = cfg.scene.entities["robot"]
    joints = list(action.joint_names)
    model = Entity(robot).spec.compile()
    initial_q = model.key("init_state").qpos
    velocities = resolve_expr(robot.init_state.joint_vel, action.joint_names, 0.0)
    properties = {}
    for name, velocity in zip(joints, velocities, strict=True):
        joint = model.joint(name)
        properties[name] = {
            "default_position": float(initial_q[joint.qposadr[0]]),
            "default_velocity": float(velocity),
            "position_limit": joint.range.tolist() if joint.limited[0] else None,
            # XM335 uses firmware position control, so it has no fixed torque PD gains.
            "stiffness": None,
            "damping": None,
        }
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
        "joint_properties": properties,
        "commands": {"reference": {"data": spec.data.relative_to(REPO_ROOT).as_posix(),
                                   "joint_key": "q", "link_key": "links", "link_order": list(LINK_NAMES)}},
        "observations": {"input": "observations", "terms_in_order": list(fields),
                         "widths": fields, "normalization": "embedded_in_policy"},
        "actions": {"joint_pos": {"output": "actions", "clip": [-1.0, 1.0],
                                 "scale": [action.scale] * len(joints), "offset": "reference_joint_pos"}},
        "hx5": {
            "actuator": {"model": "XM335 BAM", "nominal_firmware_kp": FIRMWARE_KP,
                         "deployment_firmware_kp": kp, "nominal_voltage": robot.articulation.actuators[0].vin},
            "action_filter": {"type": "first_order_lowpass", "alpha": action.alpha,
                              "initial_offset": 0.0,
                              "update": "filtered_offset = alpha * scaled_action + (1 - alpha) * previous_offset",
                              "target": "reference_joint_pos + filtered_offset"},
        },
    }


def write_sim2real(path: Path, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
