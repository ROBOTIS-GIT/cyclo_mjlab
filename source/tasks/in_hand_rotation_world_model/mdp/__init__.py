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

"""Tennis-ball spin MDP terms."""

from .actions import CUTOFF_HZ, ReferenceOffsetActionCfg, lowpass_alpha  # noqa: F401
from .events import bam_gain_voltage, palm_tilt, reset_from_start_states  # noqa: F401
from .reference import MotionPlaybackCfg  # noqa: F401
from .rewards import (  # noqa: F401
    ball_contact,
    ball_lost,
    ball_position,
    bounce,
    clip_end,
    diverged,
    finger_self_collision,
    joint_tracking,
    link_tracking,
    overspeed,
    residual_smooth,
    spin,
    spin_axis,
    steady_spin,
)
