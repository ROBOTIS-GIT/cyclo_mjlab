# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from Msornerrrr/in-hand-rotation-mjlab (0ab03eb) world_model/model.py, policy.py and record.py.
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

"""World model, actor and critic of the InHandRotationWorldModel learner."""

from dataclasses import dataclass

import torch
import torch.nn as nn

def state_slices(nj: int) -> dict[str, slice]:
    """State columns: q, qd, cmd (nj each), object p, quat (wxyz), v, w."""
    names = (("q", nj), ("qd", nj), ("cmd", nj), ("p", 3), ("quat", 4), ("v", 3), ("w", 3))
    out, i = {}, 0
    for n, d in names:
        out[n] = slice(i, i + d)
        i += d
    return out


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_exp(r: torch.Tensor) -> torch.Tensor:
    """Rotation vector -> unit quaternion; smooth at 0 (Taylor branch)."""
    th2 = (r * r).sum(-1, keepdim=True)
    th = torch.sqrt(th2.clamp_min(1e-12))
    small = th2 < 1e-8
    half_sinc = torch.where(small, 0.5 - th2 / 48.0, torch.sin(0.5 * th) / th)
    w = torch.where(small, 1.0 - th2 / 8.0, torch.cos(0.5 * th))
    return torch.cat([w, r * half_sinc], -1)


def quat_log(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion -> rotation vector (shortest), with a finite gradient at the identity."""
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = torch.sqrt((v * v).sum(-1, keepdim=True).clamp_min(1e-16))
    ang = 2.0 * torch.atan2(s, q[..., :1])
    scale = torch.where(s < 1e-6, 2.0 / q[..., :1].clamp_min(1e-6), ang / s)
    return v * scale


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix."""
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return torch.cat([c0, c1], -1)


def mlp(din: int, hidden: tuple[int, ...], dout: int, act: type[nn.Module], layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], din
    for h in hidden:
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [act()]
        d = h
    layers.append(nn.Linear(d, dout))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean / variance normalizer."""

    def __init__(self, dim: int, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.reshape(-1, x.shape[-1]).float()
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        delta = b_mean - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta.pow(2) * self.count * n / tot) / tot
        self.count = tot

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class Actor(nn.Module):
    """a = tanh(MLP(norm(obs)))."""

    def __init__(self, obs_dim: int, act_dim: int, hidden=(512, 512, 256)):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)
        self.norm = RunningNorm(obs_dim)
        self.net = mlp(obs_dim, self.hidden, act_dim, nn.ELU)
        nn.init.uniform_(self.net[-1].weight, -1e-3, 1e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
        pre = self.net(self.norm(obs))
        if noise > 0:
            pre = pre + noise * torch.randn_like(pre)
        return torch.tanh(pre)

    def checkpoint(self, **extra) -> dict:
        return dict(kind="wm_actor", obs_dim=self.obs_dim, act_dim=self.act_dim, hidden=self.hidden,
                    state_dict={k: v.detach().cpu() for k, v in self.state_dict().items()}, **extra)

    @classmethod
    def from_checkpoint(cls, ck: dict) -> "Actor":
        a = cls(ck["obs_dim"], ck["act_dim"], ck["hidden"])
        a.load_state_dict(ck["state_dict"])
        return a


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden=(256, 128)):
        super().__init__()
        self.norm = RunningNorm(in_dim)
        self.net = mlp(in_dim, tuple(hidden), 1, nn.SiLU, layer_norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


@dataclass
class WMConfig:
    nj: int = 16
    dc: int = 0
    hidden: tuple[int, ...] = (1024, 1024, 1024)
    term_hidden: tuple[int, ...] = (256, 256)
    dt: float = 0.05
    use_prev_cmd: bool = True
    layer_norm: bool = True
    bf16: bool = False


class WorldModel(nn.Module):
    """(s_t, cmd_{t+1}, ctx) -> (s_{t+1}, termination logit); the MLP predicts integrated increments."""

    def __init__(self, cfg: WMConfig):
        super().__init__()
        self.cfg = cfg
        nj = cfg.nj
        self.S = state_slices(nj)
        self.din = nj * (3 + int(cfg.use_prev_cmd)) + 3 + 6 + 3 + 3 + cfg.dc
        self.dout = 2 * nj + 12
        self.net = mlp(self.din, cfg.hidden, self.dout, nn.SiLU, cfg.layer_norm)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.term = mlp(2 * nj + 3 + 6 + 3 + 3, cfg.term_hidden, 1, nn.SiLU, cfg.layer_norm)
        self.register_buffer("x_mu", torch.zeros(self.din))
        self.register_buffer("x_sd", torch.ones(self.din))
        self.register_buffer("t_mu", torch.zeros(2 * nj + 15))
        self.register_buffer("t_sd", torch.ones(2 * nj + 15))
        self.register_buffer("o_sd", torch.ones(self.dout))

    def _feat(self, s: torch.Tensor, cmd_next: torch.Tensor, ctx: torch.Tensor | None) -> torch.Tensor:
        S = self.S
        q, qd, cmd = s[..., S["q"]], s[..., S["qd"]], s[..., S["cmd"]]
        parts = [q, qd, cmd_next - q]
        if self.cfg.use_prev_cmd:
            parts.append(cmd - q)
        parts += [s[..., S["p"]], quat_to_rot6d(s[..., S["quat"]]), s[..., S["v"]], s[..., S["w"]]]
        if self.cfg.dc:
            parts.append(ctx)
        return torch.cat(parts, -1)

    def _term_feat(self, s: torch.Tensor) -> torch.Tensor:
        S = self.S
        return torch.cat([s[..., S["q"]], s[..., S["qd"]], s[..., S["p"]], quat_to_rot6d(s[..., S["quat"]]),
                          s[..., S["v"]], s[..., S["w"]]], -1)

    def forward(self, s: torch.Tensor, cmd_next: torch.Tensor, ctx: torch.Tensor | None = None):
        """(s_{t+1}, termination logit of the step)."""
        S, dt, nj = self.S, self.cfg.dt, self.cfg.nj
        x = (self._feat(s, cmd_next, ctx) - self.x_mu) / self.x_sd
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.cfg.bf16 and x.is_cuda):
            o = self.net(x)
        o = o.float() * self.o_sd
        o_qd, o_qc = o[..., :nj], o[..., nj:2 * nj]
        o_v, o_pc = o[..., 2 * nj:2 * nj + 3], o[..., 2 * nj + 3:2 * nj + 6]
        o_w, o_rc = o[..., 2 * nj + 6:2 * nj + 9], o[..., 2 * nj + 9:2 * nj + 12]
        qd = s[..., S["qd"]] + o_qd
        q = s[..., S["q"]] + dt * qd + o_qc
        v = s[..., S["v"]] + o_v
        p = s[..., S["p"]] + dt * v + o_pc
        w = s[..., S["w"]] + o_w
        quat = quat_mul(quat_exp(dt * w + o_rc), s[..., S["quat"]])
        quat = quat / quat.norm(dim=-1, keepdim=True)
        s2 = torch.cat([q, qd, cmd_next, p, quat, v, w], -1)
        logit = self.term((self._term_feat(s2) - self.t_mu) / self.t_sd).squeeze(-1)
        return s2, logit

    @torch.no_grad()
    def fit_stats(self, s: torch.Tensor, cmd_next: torch.Tensor, ctx: torch.Tensor | None, s_next: torch.Tensor):
        """Input / output normalization from one-step transitions."""
        S, dt = self.S, self.cfg.dt
        x = self._feat(s, cmd_next, ctx)
        self.x_mu.copy_(x.mean(0))
        self.x_sd.copy_(x.std(0).clamp_min(1e-4))
        tf = self._term_feat(s_next)
        self.t_mu.copy_(tf.mean(0))
        self.t_sd.copy_(tf.std(0).clamp_min(1e-4))
        d_qd = s_next[:, S["qd"]] - s[:, S["qd"]]
        d_qc = s_next[:, S["q"]] - s[:, S["q"]] - dt * s_next[:, S["qd"]]
        d_v = s_next[:, S["v"]] - s[:, S["v"]]
        d_pc = s_next[:, S["p"]] - s[:, S["p"]] - dt * s_next[:, S["v"]]
        d_w = s_next[:, S["w"]] - s[:, S["w"]]
        d_rc = quat_log(quat_mul(s_next[:, S["quat"]], quat_conj(s[:, S["quat"]]))) - dt * s_next[:, S["w"]]
        rms = lambda d: d.pow(2).mean(0).sqrt().clamp_min(1e-6)  # noqa: E731
        sd = torch.cat([rms(d_qd), rms(d_qc), rms(d_v).mean().expand(3), rms(d_pc).mean().expand(3),
                        rms(d_w).mean().expand(3), rms(d_rc).mean().expand(3)])
        self.o_sd.copy_(sd)


class StateError(nn.Module):
    """Squared state error in units of the typical one-step change."""

    def __init__(self, nj: int):
        super().__init__()
        self.S = state_slices(nj)
        self.register_buffer("scale", torch.ones(5))  # unused, kept for checkpoint compatibility
        self.register_buffer("sq", torch.ones(nj))
        self.register_buffer("sqd", torch.ones(nj))
        self.register_buffer("sv", torch.ones(()))
        self.register_buffer("sw", torch.ones(()))
        self.register_buffer("sp", torch.ones(()))
        self.register_buffer("sr", torch.ones(()))

    @torch.no_grad()
    def fit(self, s: torch.Tensor, s_next: torch.Tensor):
        S = self.S
        r = lambda d: d.pow(2).mean().sqrt().clamp_min(1e-6)  # noqa: E731
        self.sq.copy_((s_next[:, S["q"]] - s[:, S["q"]]).pow(2).mean(0).sqrt().clamp_min(1e-5))
        self.sqd.copy_((s_next[:, S["qd"]] - s[:, S["qd"]]).pow(2).mean(0).sqrt().clamp_min(1e-4))
        self.sp.copy_(r(s_next[:, S["p"]] - s[:, S["p"]]))
        self.sv.copy_(r(s_next[:, S["v"]] - s[:, S["v"]]))
        self.sw.copy_(r(s_next[:, S["w"]] - s[:, S["w"]]))
        self.sr.copy_(r(quat_log(quat_mul(s_next[:, S["quat"]], quat_conj(s[:, S["quat"]])))))

    def forward(self, sh: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        S = self.S
        e = ((sh[..., S["q"]] - s[..., S["q"]]) / self.sq).pow(2).sum(-1)
        e = e + ((sh[..., S["qd"]] - s[..., S["qd"]]) / self.sqd).pow(2).sum(-1)
        e = e + ((sh[..., S["p"]] - s[..., S["p"]]) / self.sp).pow(2).sum(-1)
        e = e + ((sh[..., S["v"]] - s[..., S["v"]]) / self.sv).pow(2).sum(-1)
        e = e + ((sh[..., S["w"]] - s[..., S["w"]]) / self.sw).pow(2).sum(-1)
        rot = quat_log(quat_mul(sh[..., S["quat"]], quat_conj(s[..., S["quat"]])))
        return e + (rot / self.sr).pow(2).sum(-1)
