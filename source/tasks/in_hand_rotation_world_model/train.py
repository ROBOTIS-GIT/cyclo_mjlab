# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from Msornerrrr/in-hand-rotation-mjlab (0ab03eb) scripts/wm/train_yaw.py.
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

"""World-model policy training of the InHandRotationWorldModel tasks."""

import argparse
import json
import time
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from .config.hand import FIRMWARE_KP, LINK_NAMES
from .config.sim2real import sim2real_config, write_sim2real
from .export import export_run_policy
from .config.task_spec import TaskSpec
from .training.learner import Collector, Learner, make_env, write_log
from .training.networks import Actor
from .training.world_model import TennisWorldModelTask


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
        torch.save(actor.checkpoint(it=it, n_up=learner.n_up, task="in_hand_rotation_world_model_tennis_spin", obs=f"reference{task.obs_dim - 3 * task.nj}+q_rel+qd+a1",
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
                write_log(log, hist, col, task, it, learner.n_up, time.time() - t0, last_g, last_drops)
                hist, last_g, last_drops = [], col.replay.G, col.drops.clone()
        if it % args.save_every == 0:
            save(f"{it}")
    save("final")
    log.close()
    export_run_policy(spec, out / "ckpt/actor_final.pt", out)
    print("[in_hand_rotation_world_model] done", flush=True)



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
    ref, last = task.obs_dim - 3 * task.nj, task.obs_dim - task.nj
    print(f"[check] policy obs |d| reference {float((ours[:, :ref] - theirs[:, :ref]).abs().max()):.2e} "
          f"last action {float((ours[:, last:] - theirs[:, last:]).abs().max()):.2e} "
          f"joints {float((ours[:, ref:ref + task.nj] - theirs[:, ref:ref + task.nj]).abs().mean()):.2e} "
          "(observation noise)")
    env.close()
