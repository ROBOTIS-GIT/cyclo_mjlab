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

"""HX5-D20 right hand and tennis ball entities."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from source.actuators.bam import XM335BamActuator, XM335BamActuatorCfg

BASE_POS = (0.0, 0.0, 0.25)
PALM_UP = (float(np.sqrt(0.5)), 0.0, float(-np.sqrt(0.5)), 0.0)  # wxyz: -90 deg about y
FIXED_WRIST_POSE_W = BASE_POS + PALM_UP
FIRMWARE_KP = 400.0  # XM335 Position P Gain of the training (rev3 launch)
Q_NOISE = 0.01  # rad, uniform joint position noise of the policy input
QD_NOISE = 0.2  # rad/s, uniform joint velocity noise of the policy input

PALM = "hx5_d20_right_base"
FINGERS, LINKS_PER_FINGER = 5, 4


def link_index(finger: int, link: int) -> int:
    """Return the HX5 link number (1-20) of a finger (1 thumb ... 5 little) and its link (1 base ... 4 tip)."""
    return LINKS_PER_FINGER * (finger - 1) + link


JOINT_NAMES = tuple(f"finger_r_joint{k}" for k in range(1, 21))
LINK_NAMES = (PALM,) + tuple(f"finger_r_link{k}" for k in range(1, 21))
TIP_LINKS = tuple(f"finger_r_link{link_index(f, 4)}" for f in range(1, FINGERS + 1))
FINGER_COLLISION_GEOMS = (r"^finger_r_link\d+_hx5_d20_.*_collision$",)
HAND_COLLISION_GEOMS = (rf"^{PALM}_collision_\d+$",) + FINGER_COLLISION_GEOMS

def link_collision_prefix(k: int) -> str:
    """Return the name prefix of the collision geom of HX5 link k."""
    return f"finger_r_link{k}_hx5_d20_"


def hand_spec(xml: Path) -> mujoco.MjSpec:
    """Return the HX5 hand spec without its MJCF actuators and keyframes."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str((xml.parent / spec.meshdir).resolve())
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    for name in JOINT_NAMES:
        spec.joint(name).actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return spec


class HX5BamActuator(XM335BamActuator):
    """XM335 BAM actuator whose default gain is the training firmware P gain (kp_fw x kp_scale)."""

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.kp_scale.fill_(FIRMWARE_KP / self.cfg.kp_fw)
        self.default_kp_scale.fill_(FIRMWARE_KP / self.cfg.kp_fw)


@dataclass(kw_only=True)
class HX5BamActuatorCfg(XM335BamActuatorCfg):
    """XM335 BAM actuator config starting at the training firmware P gain."""

    def build(self, entity, target_ids, target_names):
        return HX5BamActuator(self, entity, target_ids, target_names)


def hand_cfg(xml: Path) -> EntityCfg:
    """Return the hand entity config driven by the XM335 BAM actuator model."""
    if not xml.is_file():
        raise FileNotFoundError(f"HX5 model missing: {xml}")
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=BASE_POS, rot=PALM_UP, joint_pos={".*": 0.0}, joint_vel={".*": 0.0}),
        spec_fn=lambda: hand_spec(xml),
        articulation=EntityArticulationInfoCfg(
            actuators=(HX5BamActuatorCfg(target_names_expr=(r"finger_r_joint\d+",)),),
            soft_joint_pos_limit_factor=0.95),
    )


def ball_spec(xml: Path) -> mujoco.MjSpec:
    """Return the ball spec: body "ball" with free joint "ball_free" and collision geom "ball"."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str((xml.parent / spec.meshdir).resolve())
    spec.texturedir = str((xml.parent / spec.texturedir).resolve())
    return spec


def ball_cfg(xml: Path) -> EntityCfg:
    return EntityCfg(spec_fn=lambda: ball_spec(xml))


def ball_radius(model: mujoco.MjModel) -> float:
    """Return the radius of the collision geom "ball" of a compiled model."""
    geom = next(i for i in range(model.ngeom) if model.geom(i).name.split("/")[-1] == "ball")
    return float(model.geom_size[geom, 0])
