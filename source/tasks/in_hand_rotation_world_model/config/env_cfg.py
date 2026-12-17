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
# Author: Dayeon Woo

"""Tennis-ball spin environment: the hand follows a retargeted motion plus a learned joint offset."""

import math

import numpy as np

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import action_acc_l2, action_rate_l2, dr, generated_commands, joint_pos_rel, joint_vel_rel, last_action, time_out
from mjlab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from source.actuators.bam import prepare_xm335_bam_fields

from .. import mdp
from .task_spec import TaskSpec
from .ball import ball_cfg
from .hand import (
    FINGER_COLLISION_GEOMS,
    HAND_COLLISION_GEOMS,
    JOINT_NAMES,
    PALM,
    Q_NOISE,
    QD_NOISE,
    configure_hand,
)

PHYS_DT = 0.002  # s, physics step; the policy step is the task data's dt
EPISODE_S = 20.0  # s
START_DROP_M = 0.008  # m, the ball starts up to this much above its settled start state; set for the tennis-ball spin task
TILT_MAX_DEG = 5.0  # largest palm tilt, applied as a sideways pull on the ball; set for the tennis-ball spin task
FRICTION_RANGE = (0.5, 1.3)  # scale of the hand and ball friction


def _policy_observations(noisy: bool) -> ObservationGroupCfg:
    joints = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)
    noise = (lambda x: UniformNoiseCfg(n_min=-x, n_max=x)) if noisy else (lambda x: None)
    return ObservationGroupCfg(terms={
        "reference": ObservationTermCfg(func=generated_commands, params={"command_name": "reference"}),
        "hand_q": ObservationTermCfg(func=joint_pos_rel, params={"asset_cfg": joints, "biased": True},
                                        noise=noise(Q_NOISE)),
        "hand_qd": ObservationTermCfg(func=joint_vel_rel, params={"asset_cfg": joints},
                                        noise=noise(QD_NOISE)),
        "prev_action": ObservationTermCfg(func=last_action, params={"action_name": "finger_offset"}),
    }, concatenate_terms=True, enable_corruption=noisy)


# reward weights: set for the tennis-ball spin task
def _rewards(tip_offset: tuple[float, ...], contact_target: tuple[float, ...], spin: float) -> dict[str, RewardTermCfg]:
    return {
        "ball_pos": RewardTermCfg(func=mdp.ball_position, weight=2.0),
        "spin": RewardTermCfg(func=mdp.spin, weight=4.0, params={"target": spin}),
        "overspeed": RewardTermCfg(func=mdp.overspeed, weight=-1.0, params={"target": spin}),
        "bounce": RewardTermCfg(func=mdp.bounce, weight=-1.0),
        "axis": RewardTermCfg(func=mdp.spin_axis, weight=-2.4),
        "steady": RewardTermCfg(func=mdp.steady_spin, weight=-1.0, params={"target": spin}),
        "contact": RewardTermCfg(func=mdp.ball_contact, weight=1.0, params={
            "tip_offset": tip_offset, "contact_target": contact_target}),
        "link_track": RewardTermCfg(func=mdp.link_tracking, weight=1.0),
        "joint_track": RewardTermCfg(func=mdp.joint_tracking, weight=1.0),
        "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.1),
        "action_acc": RewardTermCfg(func=action_acc_l2, weight=-0.1),
        "smooth": RewardTermCfg(func=mdp.residual_smooth, weight=-1.5),
        "self_touch": RewardTermCfg(func=mdp.finger_self_collision, weight=-1.0),
    }


def _randomization() -> dict[str, EventTermCfg]:
    ball = SceneEntityCfg("ball", body_names=("ball",))
    return {
        "bam_gain_voltage": EventTermCfg(func=mdp.bam_gain_voltage, mode="startup"),
        "hand_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", geom_names=HAND_COLLISION_GEOMS), "operation": "scale",
            "ranges": FRICTION_RANGE, "axes": [0]}),
        "ball_friction": EventTermCfg(func=dr.geom_friction, mode="startup", params={
            "asset_cfg": SceneEntityCfg("ball", geom_names=("ball",)), "operation": "scale",
            "ranges": FRICTION_RANGE, "axes": [0]}),
        "ball_mass": EventTermCfg(func=dr.pseudo_inertia, mode="startup", params={
            "asset_cfg": ball, "alpha_range": (0.5 * math.log(0.8), 0.5 * math.log(1.25))}),
        "encoder_offset": EventTermCfg(func=dr.encoder_bias, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "bias_range": (-0.017, 0.017)}),
        "palm_tilt": EventTermCfg(func=mdp.palm_tilt, mode="step", params={"tilt_max_deg": TILT_MAX_DEG}),
    }


def make_env_cfg(spec: TaskSpec, play: bool = False) -> ManagerBasedRlEnvCfg:
    """Return the environment config of a task."""
    if not spec.data.is_file():
        raise FileNotFoundError(f"task data missing: {spec.data} (see source/tasks/in_hand_rotation_world_model/"
                                "README.md)")
    with np.load(spec.data) as data:
        dt, tip_offset = float(data["dt"]), tuple(float(v) for v in data["tip_offset"])
        spin = float(data["spin_target"])
        contact_target = tuple(float(v) for v in data["contact_target"])
    if not abs(spin) >= mdp.rewards.MIN_SPIN:
        raise ValueError(f"task data spin_target {spin} rad/s is below {mdp.rewards.MIN_SPIN} rad/s in size")
    decimation = round(dt / PHYS_DT)
    if not math.isclose(decimation * PHYS_DT, dt):
        raise ValueError(f"task data dt {dt} s is not a multiple of the physics step {PHYS_DT} s")
    self_touch = ContactSensorCfg(
        name="self_touch",
        primary=ContactMatch(mode="geom", pattern=FINGER_COLLISION_GEOMS, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=PALM, entity="robot"),
        fields=("found",), reduce="none", num_slots=1,
    )
    reset = EventTermCfg(func=mdp.reset_from_start_states, mode="reset", params={
        "path": str(spec.data), "drop": 0.0 if play else START_DROP_M})
    events = {"reset": reset}
    events.update({"bam_fields": EventTermCfg(func=prepare_xm335_bam_fields, mode="startup")} if play
                  else _randomization())
    action = mdp.ReferenceOffsetActionCfg(entity_name="robot", joint_names=JOINT_NAMES,
                                          alpha=mdp.lowpass_alpha(mdp.CUTOFF_HZ, dt))
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(terrain=TerrainEntityCfg(terrain_type="plane"), num_envs=1, env_spacing=0.0,
                       entities={"robot": configure_hand(spec.hand_cfg()), "ball": ball_cfg(spec.ball_xml)}, sensors=(self_touch,)),
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=PHYS_DT, integrator="implicitfast", cone="elliptic",
                                           impratio=10.0, iterations=10, ls_iterations=20), nconmax=64, njmax=512),
        decimation=decimation,
        episode_length_s=EPISODE_S,
        viewer=ViewerConfig(lookat=(-0.12, 0.0, 0.33), distance=0.35, elevation=-30.0, azimuth=-60.0,
                            origin_type=ViewerConfig.OriginType.WORLD),
        commands={"reference": mdp.MotionPlaybackCfg(path=str(spec.data), weighted_starts=not play)},
        actions={"finger_offset": action},
        observations={"policy": _policy_observations(noisy=not play)},
        rewards=_rewards(tip_offset, contact_target, spin),
        terminations={
            "time_out": TerminationTermCfg(func=time_out, time_out=True),
            "diverged": TerminationTermCfg(func=mdp.diverged),
            "ball_lost": TerminationTermCfg(func=mdp.ball_lost),
            "clip_end": TerminationTermCfg(func=mdp.clip_end, time_out=True),
        },
        events=events,
    )
