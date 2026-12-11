# Copyright 2026 ROBOTIS CO., LTD.
# Copyright 2026 The in-hand-rotation-mjlab Authors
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
# This file includes modifications by ROBOTIS CO., LTD. to code derived
# from Msornerrrr/in-hand-rotation-mjlab (scripts/wm/train_yaw.py), licensed under the
# Apache License 2.0. See THIRD_PARTY_LICENSES.md for details.

"""World-model policy training of the InHandRotationWorldModel tasks."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from in_hand_rotation_mjlab.world_model.model import StateError, WMConfig, WorldModel
from in_hand_rotation_mjlab.world_model.policy import Actor, Critic
from in_hand_rotation_mjlab.world_model.replay import Replay
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from .config.task_spec import TaskSpec
from .env_cfg import make_env_cfg
from .hand import FIRMWARE_KP, LINK_NAMES
from .policy_bundle import export_run_policy, sim2real_config, write_sim2real
from .world_model import MEM_DIM, CollisionHead, M, TennisWorldModelTask

LOG_KEYS = ("wm", "term", "J", "imag_r", "v", "gn", "surv", "H", "wm_ball_mm", "wm_q_deg", "coll_prec", "coll_rec",
            "coll_env", "coll_pred")


def add_arguments(parser: argparse.ArgumentParser):
    a = parser.add_argument
    a("--out", default=None, help="run directory (default logs/in_hand_rotation_world_model/<task>/<time>; checkpoints in <out>/ckpt)")
    a("--envs", type=int, default=1024)
    a("--iters", type=int, default=4000, help="env steps (one env step per iteration)")
    a("--replay", type=int, default=1000)
    a("--horizon", type=int, default=32)
    a("--horizon-start", type=int, default=8)
    a("--horizon-ramp", type=int, default=1000, help="updates over which the horizon grows to --horizon")
    a("--starts", type=int, default=1024)
    a("--wm-batch", type=int, default=2048)
    a("--wm-steps", type=int, default=10)
    a("--wm-k", type=int, default=8)
    a("--wm-hidden", default="2048,2048,2048")
    a("--wm-only", type=int, default=200, help="updates (not env steps) fitting the world model alone")
    a("--utd", type=float, default=0.4)
    a("--noise", type=float, default=0.1)
    a("--warmup", type=int, default=64)
    a("--warmup-noise", type=float, default=0.3)
    a("--gamma", type=float, default=0.99)
    a("--lam", type=float, default=0.95)
    a("--lr", type=float, default=2e-4)
    a("--save-every", type=int, default=500, help="env steps")
    a("--log-every", type=int, default=25, help="updates")
    a("--coll-warm", type=int, default=1000, help="collision-head steps before the first update")
    a("--resume", default=None, help="ckpt/model_*.pt: continue with its world model, critic and actor")
    a("--seed", type=int, default=0)
    a("--device", default="cuda:0")


class _PreReset(RecorderTerm):
    """Record the post-step state of envs reset inside step()."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.task, self.ids, self.rows = None, None, None

    def clear(self):
        self.ids, self.rows = None, None

    def record_pre_reset(self, env_ids):
        if self.task is not None:
            self.ids = env_ids.to(self._env.device).long()
            self.rows = self.task.read_state(self.ids)


def make_env(spec: TaskSpec, n: int, seed: int, device: str) -> ManagerBasedRlEnv:
    cfg = make_env_cfg(spec)
    cfg.scene.num_envs = n
    cfg.seed = seed
    cfg.recorders = {"pre_reset": RecorderTermCfg(func=_PreReset)}
    return ManagerBasedRlEnv(cfg, device=device)


class Collector:
    """Step the envs into the replay and collision-head buffers."""

    def __init__(self, env, task, actor, args):
        self.env, self.task, self.actor, self.args = env, task, actor, args
        n, dev = env.num_envs, env.device
        self.recorder = env.recorder_manager.get_term("pre_reset")
        self.recorder.task = task
        env.reset()
        self.replay = Replay(args.replay, n, task.d_state, task.nj, task.d_ctx, 1, MEM_DIM, len(task.names), dev)
        self.coll_q = torch.zeros(args.replay, n, task.nj, device=dev)
        self.coll_y = torch.zeros(args.replay, n, len(task.collision_ids), device=dev)
        self.coll_ok = torch.zeros(args.replay, n, dtype=torch.bool, device=dev)
        self.s, self.mem, self.ctx = task.read_state(), task.read_memory(), task.read_context()
        self.episode = torch.arange(n, device=dev)
        self.n_episodes = n
        self.drops = torch.zeros((), dtype=torch.long, device=dev)
        self.noise = args.noise

    @torch.no_grad()
    def step(self):
        task, n, dev = self.task, self.env.num_envs, self.env.device
        obs = task.policy_obs(self.s, self.mem, noise=True)
        self.actor.norm.update(obs)
        a = (self.actor(obs) + self.noise * torch.randn(n, task.nj, device=dev)).clamp(-1.0, 1.0)
        self.recorder.clear()
        _, _, term, trunc, _ = self.env.step(a)
        done = (term | trunc).bool()
        s_post = task.read_state()
        s_true = s_post.clone()
        if self.recorder.ids is not None and len(self.recorder.ids):
            s_true[self.recorder.ids] = self.recorder.rows
        code = torch.where(done, torch.where(trunc.bool() & ~term.bool(), 2, 1), 0).to(torch.uint8)
        self.drops += (code == 1).sum()
        k = self.replay.G % self.replay.L
        self.replay.add(s=self.s, s_next=s_true, a=a, ctx=self.ctx, info=self.mem,
                        info_ok=torch.ones(n, dtype=torch.bool, device=dev),
                        rew=self.env.reward_manager._step_reward, done=code, epi=self.episode,
                        ep_step=self.mem[:, M["age"]].squeeze(-1).long())
        self.coll_q[k], self.coll_y[k], self.coll_ok[k] = s_post[:, task.S["q"]], task.read_collisions(), ~done
        self.s, self.mem = s_post, task.read_memory()
        if done.any():
            ids = done.nonzero().squeeze(-1)
            self.episode[ids] = torch.arange(self.n_episodes, self.n_episodes + len(ids), device=dev)
            self.n_episodes += len(ids)
            self.ctx = task.read_context()


class Learner:
    """Update the world model, actor, critic and collision head."""
    def __init__(self, task, actor, collector, args, dev):
        self.task, self.actor, self.col, self.args, self.dev = task, actor, collector, args, dev
        self.wcfg = WMConfig(nj=task.nj, dc=task.d_ctx, hidden=tuple(int(h) for h in args.wm_hidden.split(",")),
                             dt=task.dt)
        self.wm = WorldModel(self.wcfg).to(dev)
        self.err = StateError(task.nj).to(dev)
        self.c_mu = torch.zeros(task.d_ctx, device=dev)
        self.c_sd = torch.ones(task.d_ctx, device=dev)
        c = collector
        self.critic = Critic(task.critic_features(c.s[:2], c.mem[:2], c.ctx[:2]).shape[-1], hidden=(512, 512, 256)).to(dev)
        self.coll = CollisionHead(len(task.collision_ids)).to(dev)
        self.coll_fitted = False
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=args.lr)
        self.opt_pi = torch.optim.Adam(actor.parameters(), lr=args.lr, betas=(0.9, 0.95))
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=args.lr)
        self.opt_c = torch.optim.Adam(self.coll.parameters(), lr=1e-3)
        self.r_max = 8.0 * task.dt
        self.n_up = 0

    def norm_ctx(self, c):
        return (c - self.c_mu) / self.c_sd

    def state_dict(self, it):
        return dict(wm=self.wm.state_dict(), critic=self.critic.state_dict(), actor=self.actor.state_dict(),
                    err=self.err.state_dict(), c_mu=self.c_mu, c_sd=self.c_sd, n_up=self.n_up, it=it,
                    wcfg=self.wcfg.__dict__, coll=self.coll.state_dict())

    def load(self, ck):
        self.wm.load_state_dict(ck["wm"])
        self.critic.load_state_dict(ck["critic"])
        self.actor.load_state_dict(ck["actor"])
        self.err.load_state_dict(ck["err"])
        self.coll.load_state_dict(ck["coll"])
        self.c_mu.copy_(ck["c_mu"])
        self.c_sd.copy_(ck["c_sd"])
        self.n_up = ck["n_up"]
        self.coll_fitted = True
        return ck["it"]

    @torch.no_grad()
    def fit_normalizers(self):
        replay, S = self.col.replay, self.task.S
        rows = torch.arange(replay.G, device=self.dev) % replay.L
        s = replay.s[rows].reshape(-1, self.task.d_state)
        s_next = replay.s_next[rows].reshape(-1, self.task.d_state)
        ctx = replay.ctx[rows].reshape(-1, self.task.d_ctx)
        ok = replay.done[rows].reshape(-1) == 0
        self.c_mu.copy_(ctx.mean(0))
        self.c_sd.copy_(ctx.std(0).clamp_min(1e-6))
        self.wm.fit_stats(s[ok], s_next[ok][:, S["cmd"]], self.norm_ctx(ctx[ok]), s_next[ok])
        self.err.fit(s[ok], s_next[ok])

    def fit_collision(self, steps):
        col = self.col
        valid = col.coll_ok[:min(col.replay.G, col.replay.L)].nonzero()
        if not len(valid):
            return {}
        if not self.coll_fitted:
            with torch.no_grad():
                q = col.coll_q[valid[:, 0], valid[:, 1]]
                self.coll.mu.copy_(q.mean(0))
                self.coll.sd.copy_(q.std(0).clamp_min(1e-3))
            self.coll_fitted = True
        for _ in range(steps):
            pick = valid[torch.randint(len(valid), (4096,), device=self.dev)]
            x, y = col.coll_q[pick[:, 0], pick[:, 1]], col.coll_y[pick[:, 0], pick[:, 1]]
            loss = F.binary_cross_entropy_with_logits(self.coll(x), y)
            self.opt_c.zero_grad(set_to_none=True)
            loss.backward()
            self.opt_c.step()
        with torch.no_grad():
            logit = self.coll(x)
            hit = (logit > 0).float()
            tp, fp, fn = (hit * y).sum(), (hit * (1 - y)).sum(), ((1 - hit) * y).sum()
            return dict(coll_loss=loss.detach(), coll_prec=tp / (tp + fp).clamp_min(1),
                        coll_rec=tp / (tp + fn).clamp_min(1), coll_env=y.sum(-1).mean(),
                        coll_pred=torch.sigmoid(logit).sum(-1).mean())

    def fit_world_model(self):
        args, replay, S, dev = self.args, self.col.replay, self.task.S, self.dev
        terminal = (replay.done == 1).nonzero()
        for _ in range(args.wm_steps):
            g, e = replay.sample_windows(args.wm_batch, args.wm_k)
            s0, _, s_next, ctx, _ = replay.window(g, e, args.wm_k)
            c = self.norm_ctx(ctx)
            s_hat, loss_dyn = s0, 0.0
            for j in range(args.wm_k):
                s_hat, _ = self.wm(s_hat, s_next[j][..., S["cmd"]], c)
                loss_dyn = loss_dyn + self.err(s_hat, s_next[j]).mean()
            loss_dyn = loss_dyn / args.wm_k
            nt = min(len(terminal), args.wm_batch // 4)
            rows = torch.randint(0, min(replay.G, replay.L), (args.wm_batch - nt,), device=dev)
            envs = torch.randint(0, replay.s.shape[1], (args.wm_batch - nt,), device=dev)
            if nt:
                pick = terminal[torch.randint(len(terminal), (nt,), device=dev)]
                rows, envs = torch.cat([rows, pick[:, 0]]), torch.cat([envs, pick[:, 1]])
            s1, n1 = replay.s[rows, envs], replay.s_next[rows, envs]
            with torch.no_grad():
                p1, _ = self.wm(s1, n1[..., S["cmd"]], self.norm_ctx(replay.ctx[rows, envs]))
            logit = self.wm.term((self.wm._term_feat(p1) - self.wm.t_mu) / self.wm.t_sd).squeeze(-1)
            loss_term = F.binary_cross_entropy_with_logits(logit, (replay.done[rows, envs] == 1).float())
            self.opt_wm.zero_grad(set_to_none=True)
            (loss_dyn + loss_term).backward()
            torch.nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.opt_wm.step()
        with torch.no_grad():
            return dict(wm=loss_dyn.detach(), term=loss_term.detach(),
                        wm_ball_mm=(s_hat[..., S["p"]] - s_next[-1][..., S["p"]]).norm(dim=-1).mean() * 1e3,
                        wm_q_deg=(s_hat[..., S["q"]] - s_next[-1][..., S["q"]]).abs().mean() * 57.3)

    def horizon(self):
        a = self.args
        grown = int((a.horizon - a.horizon_start) * max(0, self.n_up - a.wm_only) / max(1, a.horizon_ramp))
        return min(a.horizon, a.horizon_start + grown)

    def fit_actor_critic(self):
        args, task, replay, dev = self.args, self.task, self.col.replay, self.dev
        H = self.horizon()
        self.wm.requires_grad_(False)
        self.coll.requires_grad_(False)
        g, e = replay.sample_starts(args.starts, 1)
        r0 = g % replay.L
        s, mem, ctx = replay.s[r0, e], replay.info[r0, e], self.norm_ctx(replay.ctx[r0, e])
        J, survive, discount = 0.0, torch.ones(len(g), device=dev), 1.0
        feats, rewards, conts = [], [], []
        for _ in range(H):
            with torch.no_grad():
                feats.append(task.critic_features(s, mem, ctx))
            a = self.actor(task.policy_obs(s, mem, noise=True))
            r_new = task.residual(mem, a)
            s2, logit = self.wm(s, task.command(mem, r_new), ctx)
            rates, ema, contact = task.rewards(s2, mem, a, r_new)
            r = sum(rates.values()) * task.dt
            p_end = 1 - (1 - torch.sigmoid(logit)) * (1 - task.lost_prob(s2, mem))
            J = J + discount * survive * r
            rewards.append(r.detach())
            conts.append((1 - p_end).detach())
            survive = survive * (1 - p_end)
            discount *= args.gamma
            mem = task.next_memory(mem, a, r_new, ema, contact)
            s = s2
        f_end = task.critic_features(s, mem, ctx)
        J = J + discount * survive * self.critic(f_end)
        self.opt_pi.zero_grad(set_to_none=True)
        (-J.mean()).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        torch.nn.utils.clip_grad_value_(self.actor.parameters(), 0.1)
        finite = bool(torch.stack([torch.isfinite(p.grad).all() for p in self.actor.parameters()
                                    if p.grad is not None]).all())
        if finite and self.n_up > args.wm_only:
            self.opt_pi.step()
        self.wm.requires_grad_(True)
        self.coll.requires_grad_(True)

        with torch.no_grad():
            feats.append(f_end.detach())
            X = torch.stack(feats)
            self.critic.norm.update(X)
            V = self.critic(X)
            ret, targets = V[-1], []
            for h in reversed(range(H)):
                ret = rewards[h] + args.gamma * conts[h] * ((1 - args.lam) * V[h + 1] + args.lam * ret)
                targets.append(ret)
            bound = self.r_max / (1 - args.gamma)
            T = torch.stack(targets[::-1]).clamp(-bound, bound)
        Xf, Tf = X[:-1].reshape(-1, X.shape[-1]), T.reshape(-1)
        for _ in range(5):
            for mb in torch.randperm(len(Xf), device=dev).chunk(4):
                loss_v = (self.critic(Xf[mb]) - Tf[mb]).pow(2).mean()
                self.opt_v.zero_grad(set_to_none=True)
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        return dict(J=J.mean().detach(), imag_r=torch.stack(rewards).mean() / task.dt, v=loss_v.detach(),
                    gn=grad_norm, surv=survive.mean().detach(), H=H, finite=finite)

    def update(self):
        self.n_up += 1
        stats = self.fit_world_model()
        stats.update(self.fit_collision(2))
        if self.n_up > self.args.wm_only:
            stats.update(self.fit_actor_critic())
        return stats


def train(spec: TaskSpec, args):
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = args.device
    out = Path(args.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    write_sim2real(out / "params/sim2real.yaml", sim2real_config(spec, vars(args), FIRMWARE_KP))
    env = make_env(spec, args.envs, args.seed, dev)
    task = TennisWorldModelTask(env)
    actor = Actor(task.obs_dim, task.nj).to(dev)
    col = Collector(env, task, actor, args)
    learner = Learner(task, actor, col, args, dev)
    print(f"[in_hand_rotation_world_model] envs {args.envs} dt {task.dt} rewards {task.weights}", flush=True)

    it = 0
    if args.resume:
        it = learner.load(torch.load(args.resume, map_location=dev, weights_only=False))
        print(f"[in_hand_rotation_world_model] resumed {args.resume} at it {it} update {learner.n_up}", flush=True)
    col.noise = args.noise if args.resume else args.warmup_noise
    for _ in range(args.warmup):
        col.step()
    col.noise = args.noise
    if not args.resume:
        learner.fit_normalizers()
    warm = {k: float(v) for k, v in learner.fit_collision(args.coll_warm).items()}
    print("[in_hand_rotation_world_model] collision head warm-up", warm, flush=True)
    task.collision_head = learner.coll

    def save(tag):
        torch.save(actor.checkpoint(it=it, n_up=learner.n_up, task="in_hand_rotation_world_model_tennis_spin", obs="reference83+q_rel+qd+a1",
                                    alpha=task.alpha), out / "ckpt" / f"actor_{tag}.pt")
        torch.save(learner.state_dict(it), out / "ckpt" / f"model_{tag}.pt")

    log = (out / "log.jsonl").open("a")
    t0, acc, hist = time.time(), 0.0, []
    last_g, last_drops = col.replay.G, col.drops.clone()
    while it < args.iters:
        col.step()
        it += 1
        acc += args.utd
        while acc >= 1.0:
            acc -= 1.0
            hist.append(learner.update())
            if learner.n_up % args.log_every == 0 and learner.n_up > args.wm_only:
                _log(log, hist, col, task, it, learner.n_up, time.time() - t0, last_g, last_drops)
                hist, last_g, last_drops = [], col.replay.G, col.drops.clone()
        if it % args.save_every == 0:
            save(f"{it}")
    save("final")
    log.close()
    export_run_policy(spec, out / "ckpt/actor_final.pt", out)
    print("[in_hand_rotation_world_model] done", flush=True)


def _log(log, hist, col, task, it, n_up, wall, last_g, last_drops):
    replay, n = col.replay, col.env.num_envs
    k = min(replay.G - last_g, replay.L)
    rows = torch.arange(replay.G - k, replay.G, device=replay.s.device) % replay.L
    real = replay.rew[rows].mean((0, 1))
    drops_min = int(col.drops - last_drops) / n / max(1e-9, k * task.dt / 60)
    mean = lambda key: sum(float(h[key]) for h in hist if key in h) / max(1, sum(key in h for h in hist))  # noqa: E731
    row = dict(it=it, update=n_up, wall_s=wall, real_reward_per_s=float(real.sum()), drops_per_env_min=drops_min,
               **{name: float(real[i]) for i, name in enumerate(task.names)}, **{key: mean(key) for key in LOG_KEYS})
    log.write(json.dumps(row) + "\n")
    log.flush()
    print(f"[in_hand_rotation_world_model] it {it} up {n_up} {wall / 60:.1f} min  real r/s {row['real_reward_per_s']:.2f} "
          f"spin {row['spin']:.2f} ball {row['ball_pos']:.2f} smooth {row['smooth']:.2f} drops/min {drops_min:.3f}  "
          f"imag r/s {row['imag_r']:.2f} H {row['H']:.0f} wm {row['wm']:.2f} ({row['wm_ball_mm']:.1f} mm, "
          f"{row['wm_q_deg']:.2f} deg) surv {row['surv']:.3f} collision env {row['self_touch']:.2f} "
          f"head p/r {row['coll_prec']:.2f}/{row['coll_rec']:.2f}", flush=True)


@torch.no_grad()
def check(spec: TaskSpec, n: int = 64, steps: int = 200, device: str = "cpu"):
    """Compare the world-model rewards, commands and observations with the environment."""
    args = argparse.Namespace(replay=steps + 8, noise=0.3)
    env = make_env(spec, n, 0, device)
    task = TennisWorldModelTask(env)
    col = Collector(env, task, Actor(task.obs_dim, task.nj).to(device), args)
    for _ in range(steps):
        col.step()
    replay = col.replay
    rows = torch.arange(1, replay.G, device=device) % replay.L
    s2, mem, a = replay.s_next[rows], replay.info[rows], replay.a[rows]
    ok = replay.done[rows] == 0
    r_new = task.residual(mem, a)
    rates, _, _ = task.rewards(s2, mem, a, r_new)
    print("[check] term: env mean / ours mean / mean |diff| / corr")
    for i, name in enumerate(task.names):
        y = replay.rew[rows][..., i][ok]
        if name not in rates:
            print(f"  {name:16s} env {float(y.mean()):+.4f}  (learned head, not checked)")
            continue
        x = rates[name][ok]
        corr = float(torch.corrcoef(torch.stack([x, y]))[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
        print(f"  {name:16s} env {float(y.mean()):+.4f} ours {float(x.mean()):+.4f} |d| {float((x - y).abs().mean()):.2e} "
              f"corr {corr:.4f}")
    d_cmd = (task.command(mem, r_new) - s2[..., task.S["cmd"]]).abs()[ok]
    print(f"[check] command |d| mean {float(d_cmd.mean()):.2e} (the action mask makes some rows differ)")
    robot = env.scene["robot"]
    ids = [robot.body_names.index(n) for n in LINK_NAMES]
    env.sim.forward()
    local = quat_apply_inverse(task.base_q[:, None].expand(-1, len(ids), -1),
                               robot.data.body_link_pos_w[:, ids] - task.base_p[:, None])
    d_fk = (task.fk(task.read_state()[:, task.S["q"]]) - local).norm(dim=-1)
    print(f"[check] FK |d| mean {float(d_fk.mean() * 1e3):.3f} mm max {float(d_fk.max() * 1e3):.3f} mm")
    ours, theirs = task.policy_obs(task.read_state(), task.read_memory()), env.observation_manager.compute()["policy"]
    print(f"[check] policy obs |d| reference {float((ours[:, :83] - theirs[:, :83]).abs().max()):.2e} "
          f"last action {float((ours[:, 123:] - theirs[:, 123:]).abs().max()):.2e} "
          f"joints {float((ours[:, 83:103] - theirs[:, 83:103]).abs().mean()):.2e} (observation noise)")
    env.close()
