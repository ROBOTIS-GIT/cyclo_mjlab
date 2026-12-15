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

"""HX5-D20 Rev.3 tennis-ball spin following the ROBOTIS HX5Retargeter reference."""

from source import SRC_PATH
from source.assets.robots.robotis_hand.hx5_d20_right_rev3 import (
    HX5_D20_RIGHT_REV3_XML_PATH,
    get_hx5_d20_right_rev3_cfg,
)

from ..task_spec import TaskSpec

BALL_XML = SRC_PATH / "assets/objects/tennis_ball/tennis_ball.xml"
DATA = SRC_PATH / "assets/motions/HX5_D20_rev3/tennis_spin/tennis_spin.npz"

TASK = TaskSpec(
    hand_cfg=get_hx5_d20_right_rev3_cfg,
    hand_xml=HX5_D20_RIGHT_REV3_XML_PATH,
    ball_xml=BALL_XML,
    data=DATA,
)
