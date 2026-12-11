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

"""Task description shared by the robot configurations."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg


@dataclass(frozen=True)
class TaskSpec:
    """Hand asset factory, model provenance, ball model and task data of one task."""

    hand_cfg: Callable[..., "EntityCfg"]
    # Metadata for deployment exports; construction goes through hand_cfg.
    hand_xml: Path
    ball_xml: Path
    data: Path
