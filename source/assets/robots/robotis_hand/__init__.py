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

"""ROBOTIS Hand assets loaded from the pinned robotis_hand submodule."""

from ._hx5_d20 import HandActuator
from .hx5_d20_left_rev2 import get_hx5_d20_left_rev2_cfg, get_hx5_d20_rev2_left_bam_cfg
from .hx5_d20_left_rev3 import get_hx5_d20_left_rev3_cfg, get_hx5_d20_rev3_left_bam_cfg
from .hx5_d20_right_rev2 import get_hx5_d20_rev2_right_bam_cfg, get_hx5_d20_right_rev2_cfg
from .hx5_d20_right_rev3 import get_hx5_d20_rev3_right_bam_cfg, get_hx5_d20_right_rev3_cfg

get_hx5_d20_rev2_right_cfg = get_hx5_d20_right_rev2_cfg

__all__ = [
    "HandActuator",
    "get_hx5_d20_left_rev2_cfg",
    "get_hx5_d20_rev2_left_bam_cfg",
    "get_hx5_d20_right_rev2_cfg",
    "get_hx5_d20_rev2_right_cfg",
    "get_hx5_d20_rev2_right_bam_cfg",
    "get_hx5_d20_left_rev3_cfg",
    "get_hx5_d20_rev3_left_bam_cfg",
    "get_hx5_d20_right_rev3_cfg",
    "get_hx5_d20_rev3_right_bam_cfg",
]
