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
# Author: Eunsung Kim

"""K1 Rev.3 MimicNow task configuration."""

from source import SRC_PATH
from source.tasks.blinkmimic.config.k1_rev3.robot_spec import make_robot as blinkmimic_robot

from .. import MimicNowTaskCfg, k1_robot


MOTION_PATHS = (
    SRC_PATH / "assets/motions/K1_rev3/dance1/dance1.npz",
    SRC_PATH / "assets/motions/K1_rev3/dance2/dance2.npz",
)


def make_robot():
    return k1_robot(blinkmimic_robot)


def make_task_cfg() -> MimicNowTaskCfg:
    return MimicNowTaskCfg(robot_factory=make_robot, motion_paths=MOTION_PATHS)
