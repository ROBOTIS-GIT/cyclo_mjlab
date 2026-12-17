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

"""Ball entity loaded from the MJCF set per task."""

from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg


def ball_spec(xml: Path) -> mujoco.MjSpec:
    """Return the ball spec: body "ball" with free joint "ball_free" and collision geom "ball"."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.meshdir = str((xml.parent / spec.meshdir).resolve())
    spec.texturedir = str((xml.parent / spec.texturedir).resolve())
    return spec


def ball_cfg(xml: Path) -> EntityCfg:
    return EntityCfg(spec_fn=lambda: ball_spec(xml))


def ball_radius(model: mujoco.MjModel) -> float:
    """Return the radius of the collision geom "ball" of a compiled model."""
    geom = next(i for i in range(model.ngeom) if model.geom(i).name.split("/")[-1] == "ball")
    return float(model.geom_size[geom, 0])
