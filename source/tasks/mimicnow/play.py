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

"""Interactive playback of a MimicNow policy in its tracking simulator."""

import torch

from .core import networks
from .core.evaluate import load_policy
from .core.kinematics import Kinematics
from .core.mdp import MDP
from .core.motion import MotionLib
from .core.robot import default_joint_pos_list
from .core.start_state import LegSeparator


class MimicNowPlayback:
    """One robot following one clip; implements the playback interface of BlinkMimic's viewer."""

    def __init__(self, checkpoint, motion_dir, sim_class, mjcf_path, device="cuda:0"):
        networks.AMP_DTYPE = None
        self.policy = load_policy(checkpoint).to(device)
        self.future_frames = checkpoint["args"]["goal_frames"]
        kin = Kinematics(device, mjcf_path)
        self.motion = MotionLib(motion_dir, kin, device, reserve_gib=1.)
        self.mdp = MDP(kin, self.motion, torch.tensor(default_joint_pos_list(), device=device))
        self.env = sim_class(1, self.motion, self.mdp, device, eval_mode=True)
        if checkpoint["args"]["start_gap"]:
            self.env.start_separator = LegSeparator(motion_dir, kin, device, checkpoint["args"]["start_gap"])
        self.clip_index = 0
        self.reset()

    def select_motion(self, clip_index):
        if not 0 <= clip_index < len(self.motion.names):
            raise ValueError(f"Invalid clip index: {clip_index}")
        self.clip_index = clip_index
        self.reset()

    @torch.no_grad()
    def reset(self):
        self.env.done_eval.zero_()
        self.env.failed_eval.zero_()
        self.is_finished = self.has_failed = False
        self.env.reset(torch.zeros(1, dtype=torch.long, device=self.env.device),
                       self.motion.clip_start[self.clip_index].reshape(1).clone())
        self.history = None

    @torch.no_grad()
    def step(self):
        if self.is_finished:
            self.reset()
        env = self.env
        o = self.mdp.obs(env.state(), env.a_prev, env.xi, env.f).unsqueeze(1)
        self.history = o.repeat(1, self.policy.hist, 1) if self.history is None else torch.cat((self.history[:, 1:], o), 1)
        action = self.policy(self.history, self.motion.goal(env.f, self.future_frames))
        if not torch.isfinite(action).all():
            raise ValueError("Checkpoint produced nonfinite actions")
        env.step(action)
        self.is_finished = bool(env.done_eval[0])
        self.has_failed = bool(env.failed_eval[0])
