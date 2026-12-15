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
# Author: Hyunwoo Nam

"""Shared loading helpers for the HX5-D20 Rev.2 and Rev.3 hand assets."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from source import SRC_PATH

HandActuator = Literal["xml", "bam"]

_MODEL_DIR = (
    SRC_PATH.parent / "third_party" / "robotis_hand"
    / "robotis_hand_description" / "mujoco"
)
HX5_D20_REV2_MODEL_DIR = _MODEL_DIR / "hx5_d20_rev2"
HX5_D20_REV3_MODEL_DIR = _MODEL_DIR / "hx5_d20_rev3"


def load_hand_spec(xml_path: Path) -> mujoco.MjSpec:
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"HX5-D20 model missing: {xml_path}. Run from the repository root: "
            "git submodule update --init --recursive third_party/robotis_hand"
        )
    spec = mujoco.MjSpec.from_file(str(xml_path))
    # MJLab can position this fixed palm directly. Avoid its extra mocap wrapper,
    # whose default global options would replace the XML's solver settings.
    spec.body(f"{xml_path.stem}_base").mocap = True
    # MJLab creates the reset keyframe from the explicit initial joint state.
    # Avoid retaining a second keyframe or using float64 XML keyframe tensors.
    for key in tuple(spec.keys):
        spec.delete(key)
    return spec


def _load_bam_spec(spec_fn: Callable[[], mujoco.MjSpec], joint_names: tuple[str, ...]) -> mujoco.MjSpec:
    spec = spec_fn()
    # The hand XML approximates motor current at the joint. BAM models the drive.
    for name in joint_names:
        spec.joint(name).actfrclimited = mujoco.mjtLimited.mjLIMITED_FALSE
    return spec


def make_hand_cfg(
    spec_fn: Callable[[], mujoco.MjSpec],
    joint_names: tuple[str, ...],
    *,
    actuator: HandActuator = "bam",
) -> EntityCfg:
    """Create a fixed-palm hand with the fitted XM335 model, or opt into XML servos."""
    if actuator == "bam":
        from source.actuators.bam import XM335BamActuatorCfg

        actuator_cfg = XM335BamActuatorCfg(target_names_expr=joint_names)
        spec_fn = partial(_load_bam_spec, spec_fn, joint_names)
    elif actuator == "xml":
        actuator_cfg = XmlActuatorCfg(target_names_expr=joint_names, command_field="position")
    else:
        raise ValueError(f"Unknown HX5 actuator {actuator!r}. Expected 'xml' or 'bam'.")

    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(joint_pos={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(actuators=(actuator_cfg,)),
    )
