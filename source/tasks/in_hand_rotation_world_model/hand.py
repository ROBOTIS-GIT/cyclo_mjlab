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

JOINT_NAMES = tuple(f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5))
LINK_NAMES = ("right_palm_link",) + tuple(f"right_finger{f}_link{j}" for f in range(1, 6) for j in range(1, 5))
FINGER_COLLISION_GEOMS = (r"^right_finger[1-5]_link[1-4]_col$",)
HAND_COLLISION_GEOMS = (r"^right_palm_collision(_1)?$",) + FINGER_COLLISION_GEOMS
REAL_JOINT_NAMES = tuple(f"finger_r_joint{i}" for i in range(1, 21))

BALL_RADIUS_M = 0.0335
BALL_MASS_KG = 0.058


def _is_collision(geom) -> bool:
    return geom.contype != 0 or geom.conaffinity != 0 or "collision" in geom.name


def hand_spec(xml: Path) -> mujoco.MjSpec:
    """Return the hand spec with pen-spin names, fingertip sites and no MJCF actuators."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str((xml.parent / spec.meshdir).resolve())
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)

    rename = {"hx5_d20_right_base": "right_palm_link"}
    base = spec.body("hx5_d20_right_base")
    base.name = "right_palm_link"
    for i, geom in enumerate(g for g in base.geoms if _is_collision(g)):
        geom.name = "right_palm_collision" + ("" if i == 0 else f"_{i}")
    for f in range(1, 6):
        for j in range(1, 5):
            k = 4 * (f - 1) + j
            body = spec.body(f"finger_r_link{k}")
            body.name = rename[f"finger_r_link{k}"] = f"right_finger{f}_link{j}"
            collision = [g for g in body.geoms if _is_collision(g)]
            if len(collision) != 1:
                raise ValueError(f"expected one collision geom on finger_r_link{k}, found {len(collision)}")
            collision[0].name = f"right_finger{f}_link{j}_col"
            joint = spec.joint(f"finger_r_joint{k}")
            joint.name = f"right_finger{f}_joint{j}"
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for exclude in spec.excludes:
        exclude.bodyname1 = rename.get(exclude.bodyname1, exclude.bodyname1)
        exclude.bodyname2 = rename.get(exclude.bodyname2, exclude.bodyname2)

    model = spec.compile()
    for f in range(1, 6):
        centre = model.geom_pos[model.geom(f"right_finger{f}_link4_col").id].tolist()
        spec.body(f"right_finger{f}_link4").add_site(name=f"right_finger{f}_tip", pos=centre, size=[0.003, 0, 0])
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
            actuators=(HX5BamActuatorCfg(target_names_expr=(r"right_finger.*_joint.*",)),),
            soft_joint_pos_limit_factor=0.95),
    )


def ball_spec() -> mujoco.MjSpec:
    """Return the tennis ball spec, named cube for the pen-spin object lookup."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="cube", pos=[0, 0, 0.4])
    body.add_freejoint(name="cube_free")
    body.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS_M, 0, 0], mass=BALL_MASS_KG,
                  rgba=[0.85, 0.95, 0.2, 1], friction=[1.0, 0.005, 0.0001])
    return spec


def ball_cfg() -> EntityCfg:
    return EntityCfg(spec_fn=ball_spec)
