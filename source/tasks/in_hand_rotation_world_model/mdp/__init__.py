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

"""Tennis-ball spin terms on the wuji-mjlab pen-spin task."""

from .commands import ReferenceCommandCfg  # noqa: F401
from .events import bam_gain_voltage, ball_disturbance, reset_from_start_states  # noqa: F401
from .rewards import (  # noqa: F401
    ball_contact,
    ball_lost,
    ball_position,
    bounce,
    finger_self_collision,
    overspeed,
    residual_smooth,
    spin,
    spin_axis,
    steady_spin,
)
