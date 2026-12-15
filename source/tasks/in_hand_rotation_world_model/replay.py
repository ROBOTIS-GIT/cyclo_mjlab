# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from Msornerrrr/in-hand-rotation-mjlab (0ab03eb) world_model/replay.py.
# See LICENSE.in_hand_rotation_mjlab for the upstream Apache-2.0 license.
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

"""GPU replay ring of collected env steps for world-model fitting and imagination starts."""

import torch


class Replay:
    def __init__(self, capacity: int, n_envs: int, d_state: int, d_act: int, d_ctx: int, d_frame: int, d_info: int,
                 n_rew: int, device: str, d_plant: int = 0):
        L, N = capacity, n_envs
        f = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        self.L, self.N, self.device = L, N, device
        self.s, self.s_next = f(L, N, d_state), f(L, N, d_state)
        self.a = f(L, N, d_act)
        self.ctx = f(L, N, d_ctx)
        self.frame = f(L, N, d_frame)
        self.info = f(L, N, d_info)
        self.rew = f(L, N, n_rew)
        self.plant = f(L, N, max(d_plant, 1))
        self.done = torch.zeros(L, N, dtype=torch.uint8, device=device)
        self.info_ok = torch.zeros(L, N, dtype=torch.bool, device=device)
        self.epi = torch.full((L, N), -1, dtype=torch.long, device=device)
        self.ep_step = torch.zeros(L, N, dtype=torch.long, device=device)
        self.G = 0

    def add(self, **row) -> None:
        i = self.G % self.L
        for k, v in row.items():
            getattr(self, k)[i] = v
        self.G += 1

    def _rows(self, g: torch.Tensor) -> torch.Tensor:
        return g % self.L

    def sample_windows(self, B: int, k: int):
        """B windows of k steps inside one episode."""
        lo, hi = max(0, self.G - self.L), self.G - k
        assert hi > lo, "not enough data"
        out_g, out_e, n = [], [], 0
        tries = 0
        while n < B and tries < 50:
            g = torch.randint(lo, hi + 1, (2 * B,), device=self.device)
            e = torch.randint(0, self.N, (2 * B,), device=self.device)
            j = torch.arange(k, device=self.device)[:, None]
            ep = self.epi[self._rows(g[None] + j), e[None]]
            ok = (ep == ep[:1]).all(0) & (ep[0] >= 0)
            out_g.append(g[ok])
            out_e.append(e[ok])
            n += int(ok.sum())
            tries += 1
        if n == 0:
            raise RuntimeError(f"no {k}-step window inside one episode in the replay buffer; episodes end too early")
        return torch.cat(out_g)[:B], torch.cat(out_e)[:B]

    def window(self, g, e, k):
        j = torch.arange(k, device=self.device)[:, None]
        r = self._rows(g[None] + j)
        return self.s[r[0], e], self.a[r, e], self.s_next[r, e], self.ctx[r[0], e], self.done[r, e]

    def sample_starts(self, B: int, history: int):
        """B imagination starts with ``history`` earlier steps and known info."""
        lo, hi = max(0, self.G - self.L) + history, self.G - 1
        out_g, out_e, n = [], [], 0
        tries = 0
        while n < B and tries < 50:
            g = torch.randint(lo, hi + 1, (2 * B,), device=self.device)
            e = torch.randint(0, self.N, (2 * B,), device=self.device)
            r = self._rows(g)
            ok = (self.ep_step[r, e] >= history) & self.info_ok[r, e]
            out_g.append(g[ok])
            out_e.append(e[ok])
            n += int(ok.sum())
            tries += 1
        return torch.cat(out_g)[:B], torch.cat(out_e)[:B]

    def history(self, field: str, g, e, n: int):
        """Rows g-n+1 .. g of ``field``, oldest first."""
        j = torch.arange(-n + 1, 1, device=self.device)[None]
        return getattr(self, field)[self._rows(g[:, None] + j), e[:, None]]
