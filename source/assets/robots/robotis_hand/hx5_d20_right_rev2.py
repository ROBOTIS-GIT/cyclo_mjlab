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

"""HX5-D20 Rev.2 right hand from the official robotis_hand submodule."""

import mujoco
from mjlab.entity import EntityCfg

from ._hx5_d20_rev2 import HX5_D20_REV2_MODEL_DIR, HandActuator, load_hand_spec, make_hand_cfg

HX5_D20_RIGHT_REV2_XML_PATH = HX5_D20_REV2_MODEL_DIR / "hx5_d20_right.xml"
HX5_D20_RIGHT_REV2_JOINTS = tuple(f"finger_r_joint{i}" for i in range(1, 21))


def load_hx5_d20_right_rev2_spec() -> mujoco.MjSpec:
    return load_hand_spec(HX5_D20_RIGHT_REV2_XML_PATH)


def get_hx5_d20_right_rev2_cfg(*, actuator: HandActuator = "xml") -> EntityCfg:
    return make_hand_cfg(load_hx5_d20_right_rev2_spec, HX5_D20_RIGHT_REV2_JOINTS, actuator=actuator)


def get_hx5_d20_rev2_right_bam_cfg() -> EntityCfg:
    """Drive the right hand with the fitted XM335 motor force range."""
    return get_hx5_d20_right_rev2_cfg(actuator="bam")
