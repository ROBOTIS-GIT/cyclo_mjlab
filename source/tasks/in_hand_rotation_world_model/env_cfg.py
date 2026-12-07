# Copyright 2026 ROBOTIS CO., LTD.
# Copyright 2026 Wuji Technology Co., Ltd.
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
# Author: Dayeon Woo
#
# This file includes modifications by ROBOTIS CO., LTD. to code derived
# from wuji-technology/wuji-mjlab (tasks/pen_spin), licensed under the Apache License 2.0.
# See THIRD_PARTY_LICENSES.md for details.

"""Tennis-ball spin environment built on the wuji-mjlab pen-spin task."""

import math
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr, time_out
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from wuji_mjlab.tasks.pen_spin import mdp as pen_mdp
from wuji_mjlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_spin_env_cfg

from source.actuators.bam import prepare_xm335_bam_fields

from . import mdp
from .config.task_spec import TaskSpec
from .hand import (
    BALL_RADIUS_M,
    FINGER_COLLISION_GEOMS,
    FIXED_WRIST_POSE_W,
    HAND_COLLISION_GEOMS,
    JOINT_NAMES,
    LINK_NAMES,
    ball_cfg,
    hand_cfg,
)
from .mdp.rewards import SPIN_TARGET

PHYS_DT = 0.002  # s
DECIMATION = 10
EPISODE_S = 20.0  # s
ACTION_ALPHA = 0.5
START_DROP_M = 0.008
TILT_MAX_DEG = 5.0
FRICTION_RANGE = (0.5, 1.3)


def _joints():
    return SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)


def _links():
    return SceneEntityCfg("robot", body_names=LINK_NAMES, preserve_order=True)


def make_env_cfg(spec: TaskSpec, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Return the environment config of a task."""
    missing = [p for p in (spec.motion_dir / "recipe.json", *spec.start_states) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"task data missing: {', '.join(map(str, missing))} (not distributed with the "
                                "repository; see source/tasks/in_hand_rotation_world_model/README.md)")
    cfg = make_pen_spin_env_cfg()
    cfg.scene.entities["robot"] = hand_cfg(spec.hand_xml)
    cfg.scene.entities["object"] = ball_cfg()
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name="finger_collision",
        primary=ContactMatch(mode="geom", pattern=FINGER_COLLISION_GEOMS, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="right_palm_link", entity="robot"),
        fields=("found",), reduce="none", num_slots=1,
    ),)
    cfg.sim = SimulationCfg(
        mujoco=MujocoCfg(timestep=PHYS_DT, integrator="implicitfast", cone="elliptic", impratio=10.0, iterations=10,
                         ls_iterations=20),
        nconmax=64, njmax=512,
    )
    cfg.decimation = DECIMATION
    cfg.episode_length_s = EPISODE_S
    cfg.viewer.lookat = (-0.12, 0.0, 0.33)
    cfg.viewer.distance = 0.35

    motion = mdp.ReferenceCommandCfg.from_cfg(cfg.commands["motion"])
    motion.recipe_path = str(Path(spec.motion_dir) / "recipe.json")
    motion.joint_names = JOINT_NAMES
    motion.link_names = LINK_NAMES
    motion.fixed_wrist_pose_w = FIXED_WRIST_POSE_W
    motion.axis_point_radius_m = BALL_RADIUS_M
    motion.trajectory_sampling_mode = "uniform" if play else "adaptive"
    motion.adaptive_sampling_uniform_mix = 0.2
    motion.adaptive_sampling_bin_seconds = 0.5
    motion.first_frame_hold_prob = 0.0
    cfg.commands["motion"] = motion

    policy = cfg.observations["policy"]
    policy.terms.pop("object_pose")
    for group in ("policy", "critic"):
        for term in ("joint_pos", "joint_vel"):
            cfg.observations[group].terms[term].params["asset_cfg"] = _joints()
    cfg.observations["critic"].terms["joint_position_error"].params["joint_cfg"] = _joints()
    for term in ("link_pos", "link_position_error"):
        cfg.observations["critic"].terms[term].params["link_cfg"] = _links()
    if play:
        policy.terms["joint_pos"].noise = None
        policy.terms["joint_vel"].noise = None
        for group in cfg.observations.values():
            group.enable_corruption = False

    action = cfg.actions["joint_pos"]
    action.actuator_names = ("right_finger.*_joint.*",)
    action.alpha = ACTION_ALPHA

    cfg.rewards = {
        "ball_pos": RewardTermCfg(func=mdp.ball_position, weight=2.0),
        "spin": RewardTermCfg(func=mdp.spin, weight=4.0, params={"target": SPIN_TARGET}),
        "overspeed": RewardTermCfg(func=mdp.overspeed, weight=-1.0, params={"target": SPIN_TARGET}),
        "bounce": RewardTermCfg(func=mdp.bounce, weight=-1.0),
        "axis": RewardTermCfg(func=mdp.spin_axis, weight=-2.4),
        "steady": RewardTermCfg(func=mdp.steady_spin, weight=-1.0, params={"target": SPIN_TARGET}),
        "contact": RewardTermCfg(func=mdp.ball_contact, weight=1.0),
        "link_pos": RewardTermCfg(func=pen_mdp.link_position_tracking_reward, weight=1.0, params={
            "link_cfg": _links(), "robot_cfg": SceneEntityCfg("robot", body_names=("right_palm_link",))}),
        "joint_pos": RewardTermCfg(func=pen_mdp.joint_position_tracking_reward, weight=1.0,
                                   params={"joint_cfg": _joints()}),
        "action_rate": RewardTermCfg(func=pen_mdp.action_rate_combined, weight=-0.1),
        "smooth": RewardTermCfg(func=mdp.residual_smooth, weight=-1.5),
        "finger_collision": RewardTermCfg(func=mdp.finger_self_collision, weight=-1.0),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=time_out, time_out=True),
        "unstable": TerminationTermCfg(func=pen_mdp.numerical_instability, params={"object_cfg": mdp.rewards.OBJECT}),
        "ball_lost": TerminationTermCfg(func=mdp.ball_lost, time_out=False),
        "reference_end": TerminationTermCfg(func=pen_mdp.reference_end, time_out=True),
    }

    reset = EventTermCfg(func=mdp.reset_from_start_states, mode="reset", params={
        "paths": tuple(str(p) for p in spec.start_states), "drop": 0.0 if play else START_DROP_M})
    cfg.metrics = {}
    if play:
        cfg.events = {"reset": reset, "bam_fields": EventTermCfg(func=prepare_xm335_bam_fields, mode="startup")}
        cfg.curriculum = {}
        return cfg

    cfg.events = {
        "reset": reset,
        "bam_gain_voltage": EventTermCfg(func=mdp.bam_gain_voltage, mode="startup"),
        "robot_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=HAND_COLLISION_GEOMS), "operation": "scale",
            "ranges": FRICTION_RANGE, "axes": [0]}),
        "object_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": SceneEntityCfg("object", geom_names=("cube",)), "operation": "scale",
            "ranges": FRICTION_RANGE, "axes": [0]}),
        "object_mass": EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
            "asset_cfg": SceneEntityCfg("object", body_names=("cube",)),
            "alpha_range": (0.5 * math.log(0.8), 0.5 * math.log(1.25))}),
        "encoder_bias": EventTermCfg(func=dr.encoder_bias, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "bias_range": (-0.017, 0.017)}),
        "object_disturbance": EventTermCfg(func=mdp.ball_disturbance, mode="step", params={
            "tilt_max_deg": TILT_MAX_DEG,
            "asset_cfg": SceneEntityCfg("object", body_names=("cube",)),
            "grav_mult_range": (0.1, 0.3), "angular_accel": 20.0,
            "active_s_range": (0.05, 0.15), "silence_s_range": (1.0, 3.0), "decay_to_frac": 0.02,
            "warmup_time_s": 1.0, "curriculum_term": "disturbance_success_rate"}),
    }
    cfg.curriculum = {
        "disturbance_success_rate": CurriculumTermCfg(
            func=pen_mdp.linear_step_curriculum, params={"total_env_steps": 240_000, "warmup_env_steps": 40_000}),
    }
    action.mask_prob = 0.06
    action.mask_duration_max = 5
    action.mask_curriculum_term = "disturbance_success_rate"
    return cfg
