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
#
# Additional notices:
# This module extends the reference command of wuji-technology/wuji-mjlab
# (tasks/pen_spin), licensed under the Apache License 2.0.
# See THIRD_PARTY_LICENSES.md for details.

"""Reference command that reads its clips next to the recipe."""

import dataclasses
import functools
from pathlib import Path

from wuji_mjlab.tasks.pen_spin.mdp import commands as wuji_commands
from wuji_mjlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommand, SingleHandTrackingCommandCfg


class ReferenceCommand(SingleHandTrackingCommand):
    def __init__(self, cfg, env):
        resolve = wuji_commands.resolve_recipe
        wuji_commands.resolve_recipe = functools.partial(resolve, clips_root=Path(cfg.recipe_path).parent / "clips")
        try:
            super().__init__(cfg, env)
        finally:
            wuji_commands.resolve_recipe = resolve


@dataclasses.dataclass(kw_only=True)
class ReferenceCommandCfg(SingleHandTrackingCommandCfg):
    def build(self, env):
        return ReferenceCommand(self, env)

    @classmethod
    def from_cfg(cls, cfg: SingleHandTrackingCommandCfg) -> "ReferenceCommandCfg":
        return cls(**{f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)})
