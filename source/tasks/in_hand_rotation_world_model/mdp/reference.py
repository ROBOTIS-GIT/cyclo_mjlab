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

"""Retargeted hand motion played back one frame per control step."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from ..config.hand import PALM

def palm_frame(robot):
    """Return the palm position and orientation in the world."""
    i = robot.body_names.index(PALM)
    return robot.data.body_link_pos_w[:, i], robot.data.body_link_quat_w[:, i]


@dataclass(frozen=True)
class ReferenceMotion:
    """Hand joint angles, ball pose and link positions of one clip, all in the palm frame."""

    q: torch.Tensor  # (T, J)
    ball: torch.Tensor  # (T, 7) position + wxyz
    links: torch.Tensor  # (T, L, 3)
    dt: float

    @classmethod
    def load(cls, path, device):
        with np.load(path) as f:
            arrays = {k: torch.as_tensor(f[k], dtype=torch.float32, device=device) for k in ("q", "ball", "links")}
            return cls(**arrays, dt=float(f["dt"]))

    def __len__(self):
        return self.q.shape[0]


@dataclass(kw_only=True)
class MotionPlaybackCfg(CommandTermCfg):
    """Playback of a reference clip; starts are drawn from failure-weighted windows when training."""

    path: str
    weighted_starts: bool = True
    window_s: float = 1.0  # s
    uniform_share: float = 0.1
    forget: float = 0.999
    resampling_time_range: tuple[float, float] = (3600.0, 3600.0)  # s, longer than any episode

    def build(self, env):
        return MotionPlayback(self, env)


class MotionPlayback(CommandTerm):
    """Per-env clip time; the command is the reference joint angles and link positions."""

    def __init__(self, cfg: MotionPlaybackCfg, env):
        super().__init__(cfg, env)
        self.clip = ReferenceMotion.load(Path(cfg.path), self.device)
        if abs(self.clip.dt - env.step_dt) > 1e-6:
            raise ValueError(f"reference dt {self.clip.dt} differs from the control step {env.step_dt}")
        self.length = len(self.clip)
        self.t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.first = torch.zeros_like(self.t)
        width = max(1, round(cfg.window_s / self.clip.dt))
        self.window = width
        n = -(-(self.length - 1) // width)
        self.tries = torch.zeros(n, device=self.device)
        self.fails = torch.zeros(n, device=self.device)

    @property
    def frame(self):
        return self.t.clamp(0, self.length - 1)

    @property
    def q_ref(self):
        return self.clip.q[self.frame]

    @property
    def ball_ref(self):
        return self.clip.ball[self.frame]

    @property
    def links_ref(self):
        return self.clip.links[self.frame]

    @property
    def command(self):
        f = self.frame
        return torch.cat((self.clip.q[f], self.clip.links[f].flatten(1)), -1)

    def draw_start(self, env_ids):
        """Score the finished episodes by their start window and draw new start frames."""
        self._score(env_ids)
        n = len(env_ids)
        if not self.cfg.weighted_starts:
            return torch.zeros(n, dtype=torch.long, device=self.device)
        rate = (self.fails + 1) / (self.tries + 2)
        weight = self.cfg.uniform_share / len(rate) + (1 - self.cfg.uniform_share) * rate / rate.sum()
        window = torch.multinomial(weight, n, replacement=True)
        offset = (torch.rand(n, device=self.device) * self.window).long()
        return (window * self.window + offset).clamp(max=self.length - 2)

    def begin(self, env_ids, start):
        self.t[env_ids] = start
        self.first[env_ids] = start

    def _score(self, env_ids):
        if not self.cfg.weighted_starts:
            return
        done = self._env.episode_length_buf[env_ids] > 0
        failed = self._env.termination_manager.terminated[env_ids][done].float()
        window = (self.first[env_ids][done] // self.window).clamp(max=len(self.tries) - 1)
        self.tries.mul_(self.cfg.forget).index_add_(0, window, torch.ones_like(failed))
        self.fails.mul_(self.cfg.forget).index_add_(0, window, failed)

    def _resample_command(self, env_ids):
        pass

    def compute(self, dt, env_ids=None):
        self.advance = (torch.as_tensor(dt, device=self.device) > 0).long()  # reset passes dt 0: keep the start frame
        super().compute(dt, env_ids)

    def _update_command(self, env_ids=None):
        if env_ids is None:
            self.t += self.advance
        else:
            self.t[env_ids] += self.advance

    def _update_metrics(self):
        pass
