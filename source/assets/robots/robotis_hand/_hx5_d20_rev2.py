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

"""Shared loading helpers for the HX5-D20 Rev.2 left and right assets."""

from collections.abc import Callable
from pathlib import Path

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from source import SRC_PATH

HX5_D20_REV2_MODEL_DIR = (
    SRC_PATH.parent / "third_party" / "robotis_hand"
    / "robotis_hand_description" / "mujoco" / "hx5_d20_rev2"
)


def load_hand_spec(xml_path: Path) -> mujoco.MjSpec:
    if not xml_path.is_file():
        raise FileNotFoundError(
            f"HX5-D20 Rev.2 model missing: {xml_path}. Run from the repository root: "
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


def make_hand_cfg(
    spec_fn: Callable[[], mujoco.MjSpec], joint_names: tuple[str, ...],
) -> EntityCfg:
    """Create a fixed-palm hand with the model's position servos and limits.

    XmlActuatorCfg wraps the existing 20 servos without replacing their gains,
    damping, torque limits, collision geometry or joint order.
    """
    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(joint_pos={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(
                target_names_expr=joint_names,
                command_field="position",
            ),),
        ),
    )
