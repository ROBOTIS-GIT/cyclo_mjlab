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

"""Low-pass joint offsets added to the reference motion."""

import math
from dataclasses import dataclass

import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg


CUTOFF_HZ = 5.0  # low-pass cutoff of the policy offset


def lowpass_alpha(cutoff_hz: float, dt: float) -> float:
    """Return the smoothing factor of a first-order low-pass filter."""
    return 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)


def filtered_offset(previous, action, scale, alpha):
    """Return the offset after one step of the first-order filter on the bounded action."""
    return alpha * scale * action.clamp(-1.0, 1.0) + (1 - alpha) * previous


@dataclass(kw_only=True)
class ReferenceOffsetActionCfg(ActionTermCfg):
    """Joint targets = reference + filtered policy offset - encoder bias."""

    joint_names: tuple[str, ...]
    scale: float = 0.5  # rad per unit action
    alpha: float  # offset filter factor per policy step, lowpass_alpha(CUTOFF_HZ, step dt)

    def build(self, env):
        return ReferenceOffsetAction(self, env)


class ReferenceOffsetAction(ActionTerm):
    """Policy offsets on the reference joint angles."""

    cfg: ReferenceOffsetActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ids, _ = self._entity.find_joints(cfg.joint_names, preserve_order=True)
        self.joint_ids = torch.tensor(ids, device=self.device, dtype=torch.long)
        n, j = self.num_envs, len(ids)
        self.raw = torch.zeros(n, j, device=self.device)
        self.offset = torch.zeros_like(self.raw)
        self.target = torch.zeros_like(self.raw)

    @property
    def action_dim(self):
        return self.raw.shape[1]

    @property
    def raw_action(self):
        return self.raw

    def process_actions(self, actions):
        self.raw[:] = actions
        self.offset[:] = filtered_offset(self.offset, actions, self.cfg.scale, self.cfg.alpha)
        motion = self._env.command_manager.get_term("reference")
        bias = self._entity.data.encoder_bias[:, self.joint_ids]
        self.target[:] = motion.q_ref + self.offset - bias

    def apply_actions(self):
        self._entity.set_joint_position_target(self.target, joint_ids=self.joint_ids)

    def reset(self, env_ids=None):
        i = slice(None) if env_ids is None else env_ids
        for x in (self.raw, self.offset, self.target):
            x[i] = 0
