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

"""HX5-D20 Rev.2 right hand, preserving the upstream MJCF actuators."""

from functools import lru_cache

import mujoco
from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from source import SRC_PATH

HX5_D20_REV2_MODEL_DIR = (
    SRC_PATH.parent / "third_party" / "robotis_hand"
    / "robotis_hand_description" / "mujoco" / "hx5_d20_rev2"
)
HX5_D20_REV2_RIGHT_XML = HX5_D20_REV2_MODEL_DIR / "hx5_d20_right.xml"
HX5_D20_REV2_RIGHT_JOINTS = tuple(f"finger_r_joint{i}" for i in range(1, 21))


def load_hx5_d20_rev2_right_spec() -> mujoco.MjSpec:
    if not HX5_D20_REV2_RIGHT_XML.is_file():
        raise FileNotFoundError(
            "HX5-D20 Rev.2 model missing. Run from the repository root: "
            "git submodule update --init --recursive third_party/robotis_hand"
        )
    spec = mujoco.MjSpec.from_file(str(HX5_D20_REV2_RIGHT_XML))
    # MJLab creates the reset keyframe from the explicit initial joint state.
    # Avoid retaining a second keyframe or using float64 XML keyframe tensors.
    for key in tuple(spec.keys):
        spec.delete(key)
    return spec


@lru_cache(maxsize=1)
def right_joint_ranges() -> tuple[tuple[float, float], ...]:
    """Read limits in natural joint order from the actual submodule model."""
    model = load_hx5_d20_rev2_right_spec().compile()
    names = tuple(model.joint(i).name for i in range(model.njnt))
    if names != HX5_D20_REV2_RIGHT_JOINTS or model.nu != len(names):
        raise ValueError("Expected the HX5-D20 Rev.2 right model's 20 joints and actuators")
    return tuple(tuple(map(float, limits)) for limits in model.jnt_range)


def get_hx5_d20_rev2_right_cfg() -> EntityCfg:
    """Create a fixed-palm hand with the model's position servos and limits.

    XmlActuatorCfg wraps the existing 20 servos without replacing their gains,
    damping, torque limits, collision geometry or joint order.
    """
    return EntityCfg(
        spec_fn=load_hx5_d20_rev2_right_spec,
        init_state=EntityCfg.InitialStateCfg(joint_pos={".*": 0.0}),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(
                target_names_expr=HX5_D20_REV2_RIGHT_JOINTS,
                command_field="position",
            ),),
        ),
    )
