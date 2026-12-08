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

from ..task_spec import TaskSpec

HAND_XML = SRC_PATH.parent / "third_party/robotis_hand/robotis_hand_description/mujoco/hx5_d20_rev3/hx5_d20_right.xml"
MOTION_DIR = SRC_PATH / "assets/motions/HX5_D20_rev3/tennis_spin"

TASK = TaskSpec(
    hand_xml=HAND_XML,
    reference=MOTION_DIR / "reference/hx5_retargeter.npz",
    start_states=(MOTION_DIR / "start_states/generic_cradle.npz", MOTION_DIR / "start_states/hx5_retargeter.npz"),
)
