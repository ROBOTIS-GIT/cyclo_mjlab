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

"""Registered MimicNow task configurations."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blinkmimic.robot import RobotSpec


@dataclass(frozen=True)
class MimicNowTaskCfg:
    robot_factory: Callable[[], "RobotSpec"]
    # Each entry may be an NPZ file, a directory (recursive), or a glob pattern.
    motion_paths: tuple[Path, ...]


def k1_robot(blinkmimic_robot):
    """BlinkMimic's K1 (asset, collision hulls, gains) with MimicNow's nominal pose and constraint capacity."""
    from source.tasks.blinkmimic.runtime import prepare

    prepare()
    from ..core.robot import DEFAULT_JOINT_POS

    spec = blinkmimic_robot()

    def robot_cfg():
        cfg = spec.robot_cfg()
        cfg.init_state.joint_pos = dict(DEFAULT_JOINT_POS)
        return cfg

    return replace(spec, robot_cfg=robot_cfg, default_joint_pos=dict(DEFAULT_JOINT_POS), njmax=500)


# Define the configuration type before importing tasks that instantiate it.
from .k1_rev1 import TASKS as REV1_TASKS  # noqa: E402
from .k1_rev2 import TASKS as REV2_TASKS  # noqa: E402
from .k1_rev3 import TASKS as REV3_TASKS  # noqa: E402

TASKS = {**REV1_TASKS, **REV2_TASKS, **REV3_TASKS}
