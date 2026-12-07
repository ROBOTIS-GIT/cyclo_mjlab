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

"""In-hand ball rotation with a world-model policy (InHandRotationWorldModel)."""

import sys
from pathlib import Path

from source import SRC_PATH

REPO_ROOT = SRC_PATH.parent
LOG_ROOT = Path("logs/in_hand_rotation_world_model")

THIRD_PARTY_SRC = (REPO_ROOT / "third_party/wuji_mjlab/src", REPO_ROOT / "third_party/in_hand_rotation_mjlab/src")

# The learner packages pin other torch / mujoco-warp versions, so they are imported from their sources, not installed.
for _src in THIRD_PARTY_SRC:
    if _src.is_dir() and str(_src) not in sys.path:
        sys.path.insert(0, str(_src))


def require_third_party():
    """Raise with the setup command when a learner submodule is missing."""
    missing = [str(src.parent.relative_to(REPO_ROOT)) for src in THIRD_PARTY_SRC if not src.is_dir()]
    if missing:
        raise SystemExit(f"{', '.join(missing)} missing. Run: git submodule update --init {' '.join(missing)}")
