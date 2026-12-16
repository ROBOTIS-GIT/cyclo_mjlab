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

"""Policy evaluation in the play environment."""

import json

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from .config.task_spec import TaskSpec
from .config.env_cfg import make_env_cfg
from .config.hand import FINGERS, FIRMWARE_KP, LINKS_PER_FINGER, link_collision_prefix, link_index
from .mdp.rewards import collision_ids, geom_index
from .training.policy import load_actor

DEG = 180.0 / np.pi
FAST_TAU = 0.15
SKIP = 10
MIN_STEPS = 20  # valid steps an env needs before its wobble counts


def make_play_cfg(spec: TaskSpec, n: int, seconds: float, seed: int) -> ManagerBasedRlEnvCfg:
    """Return the play config with a fingertip-ball contact sensor."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = make_env_cfg(spec, play=True)
    cfg.scene.num_envs = n
    cfg.episode_length_s = seconds
    cfg.seed = seed
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name="ball_tip",
        primary=ContactMatch(mode="geom", pattern=tuple(f"^{link_collision_prefix(link_index(f, LINKS_PER_FINGER))}.*_collision$" for f in range(1, FINGERS + 1)),
                             entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="ball", entity="ball"),
        fields=("found",), reduce="none", num_slots=1),)
    return cfg


def make_play_env(spec: TaskSpec, n: int, seconds: float, seed: int) -> ManagerBasedRlEnv:
    return ManagerBasedRlEnv(make_play_cfg(spec, n, seconds, seed), device="cpu")


def set_kp(env, kp):
    """Set the BAM firmware P gain of every env."""
    for actuator in env.scene["robot"].actuators:
        actuator.set_gains(slice(None), kp_scale=torch.full((env.num_envs, 1), kp / actuator.cfg.kp_fw, device=env.device))


class VideoWriter:
    """Render env 0 of each step to an mp4 file."""

    def __init__(self, env, path, overlay=None, first_frame_png=None):
        import imageio
        import mujoco

        self.mujoco, self.imageio, self.overlay, self.png = mujoco, imageio, overlay, first_frame_png
        self.model = env.sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, 720, 960)
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = (-0.12, 0.0, 0.30)
        self.camera.distance, self.camera.elevation, self.camera.azimuth = 0.40, -55, 150
        self.writer = imageio.get_writer(path, fps=round(1 / env.step_dt), codec="libx264", quality=8,
                                         macro_block_size=1)

    def __call__(self, env, t):
        sim, data, model = env.sim.data, self.data, self.model
        data.qpos[:], data.qvel[:] = sim.qpos[0].cpu().numpy(), sim.qvel[0].cpu().numpy()
        if model.nmocap:
            data.mocap_pos[:], data.mocap_quat[:] = sim.mocap_pos[0].cpu().numpy(), sim.mocap_quat[0].cpu().numpy()
        self.mujoco.mj_forward(model, data)
        self.renderer.update_scene(data, self.camera)
        if self.overlay is not None:
            self.overlay(self.renderer, data)
        image = self.renderer.render()
        if t == 0 and self.png:
            self.imageio.imwrite(self.png, image)
        self.writer.append_data(image)

    def close(self):
        self.writer.close()


@torch.no_grad()
def rollout(env, actor, kp, steps, frame_cb=None):
    """Run the actor and return the evaluation metrics."""
    n = env.num_envs
    if steps <= SKIP + MIN_STEPS:
        raise ValueError(f"evaluation needs more than {(SKIP + MIN_STEPS) * env.step_dt:.2f} s, got "
                         f"{steps * env.step_dt:.2f} s")
    obs, _ = env.reset()
    set_kp(env, kp)
    robot, ball = env.scene["robot"], env.scene["ball"]
    motion = env.command_manager.get_term("reference")
    action = env.action_manager.get_term("finger_offset")
    joints = action.joint_ids
    collision = env.scene["self_touch"]
    coll_ids = collision_ids(collision)
    tips = env.scene["ball_tip"]
    tip_names = [n.split("/")[-1] for n in tips.primary_names]
    tip_ids = [geom_index(tip_names, link_index(f, LINKS_PER_FINGER)) for f in range(1, FINGERS + 1)]
    spin_target = float(env.reward_manager.get_term_cfg("spin").params["target"])

    alpha = env.step_dt / FAST_TAU
    alive, ended = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    life = torch.full((n,), float(steps))
    fast = torch.zeros(n)
    rec = {k: [] for k in ("ok", "wz", "fast", "wxy", "vz", "bz", "ref", "jv", "contact", "dtarget", "collisions")}
    prev_target = None
    for t in range(steps):
        obs, _, term, trunc, _ = env.step(actor(obs["policy"]))
        done = term | trunc
        w = ball.data.root_link_ang_vel_w
        ok = alive & ~ended & ~done
        fast = torch.where(ok, (1 - alpha) * fast + alpha * w[:, 2], fast)
        target = action.target.clone()
        rec["ok"].append(ok)
        rec["wz"].append(w[:, 2].clone())
        rec["fast"].append(fast.clone())
        rec["wxy"].append(w[:, :2].norm(dim=1))
        rec["vz"].append(ball.data.root_link_lin_vel_w[:, 2].abs())
        rec["bz"].append(ball.data.root_link_pos_w[:, 2] * 1000)
        rec["ref"].append((robot.data.joint_pos[:, joints] - motion.q_ref).abs().mean(1) * DEG)
        rec["jv"].append(robot.data.joint_vel[:, joints].abs().mean(1) * DEG)
        rec["contact"].append((tips.data.found[:, tip_ids] > 0).float())
        rec["dtarget"].append(target - prev_target if prev_target is not None else torch.zeros_like(target))
        rec["collisions"].append((collision.data.found[:, coll_ids] > 0).float().sum(-1))
        prev_target = target
        fell = term & alive & ~ended
        life = torch.where(fell, torch.full_like(life, t + 1.0), life)
        alive &= ~fell
        ended |= trunc & ~term & (t + 1 < steps)
        if frame_cb is not None:
            frame_cb(env, t)

    r = {k: torch.stack(v)[SKIP:] for k, v in rec.items()}
    ok = r["ok"]
    d = r["dtarget"] * DEG
    pair = ok[1:]
    d2 = (d[1:] - d[:-1]).abs()[pair]
    flips = ((d[1:] * d[:-1]) < 0).float()[pair]
    fast = r["fast"]
    wobble = [float(fast[ok[:, i], i].std()) for i in range(n) if ok[:, i].sum() > MIN_STEPS]
    if not wobble:
        print(f"[WARN] no env held the ball for more than {MIN_STEPS} evaluated steps; ball metrics may be NaN",
              flush=True)
    bz = r["bz"][ok].numpy()
    return dict(
        kp=kp, hold=float(alive.float().mean()), life_s=float(life.mean() * env.step_dt),
        wz=float(r["wz"][ok].mean()), wrong_way=float((fast[ok] * np.sign(spin_target) < 0).float().mean()),
        wobble=float(np.mean(wobble)) if wobble else float("nan"), wxy=float(r["wxy"][ok].mean()),
        bounce=float((r["vz"][ok] > 0.05).float().mean()),
        ball_z_mm=float(r["bz"][ok].mean()), ball_z_p10_mm=float(np.percentile(bz, 10)) if bz.size else float("nan"),
        contact=[round(float(x), 3) for x in r["contact"][ok].mean(0)], ref_deg=float(r["ref"][ok].mean()),
        joint_speed=float(r["jv"][ok].mean()), target_speed=float(d.abs().mean(-1)[ok].mean() / env.step_dt),
        target_d2=float(d2.mean()), target_d2_by_joint=[round(float(x), 3) for x in d2.mean(0).reshape(FINGERS, LINKS_PER_FINGER).mean(0)],
        flips=float(flips.mean()), collision_steps=float((r["collisions"][ok] > 0).float().mean()),
        collision_links=float(r["collisions"][ok].mean()),
    )


def report(r):
    print(f"kp {r['kp']:.0f}: held {r['hold']:.0%} (mean {r['life_s']:.1f} s)  spin {r['wz']:+.2f} rad/s, "
          f"wrong way {r['wrong_way']:.1%}, wobble {r['wobble']:.2f}, sideways {r['wxy']:.2f}  bounce {r['bounce']:.1%}  "
          f"ball z {r['ball_z_mm']:.1f} mm (p10 {r['ball_z_p10_mm']:.1f})  tip contact {r['contact']}", flush=True)
    print(f"       reference {r['ref_deg']:.1f} deg  joint speed {r['joint_speed']:.1f} deg/s  target "
          f"{r['target_speed']:.1f} deg/s, 2nd diff {r['target_d2']:.2f} deg (joint 1..4 {r['target_d2_by_joint']}), "
          f"flips {r['flips']:.1%}  self-collision {r['collision_steps']:.1%} of steps ({r['collision_links']:.3f} links)",
          flush=True)


def evaluate(spec: TaskSpec, checkpoint, n=16, kps=(FIRMWARE_KP,), seconds=20.0, seed=7, out=None):
    """Evaluate a checkpoint at each BAM P gain."""
    actor = load_actor(checkpoint)
    env = make_play_env(spec, n, seconds, seed)
    results = []
    for kp in kps:
        results.append(rollout(env, actor, kp, int(seconds / env.step_dt)))
        report(results[-1])
    env.close()
    if out:
        with open(out, "w") as f:
            json.dump(json.loads(json.dumps(results), parse_constant=lambda _: None), f, indent=1)  # NaN -> null
    return results


def record_video(spec: TaskSpec, checkpoint, out, seconds=60.0, seed=7, kp=FIRMWARE_KP):
    """Record one rollout of a checkpoint to an mp4 file."""
    actor = load_actor(checkpoint)
    env = make_play_env(spec, 1, seconds, seed)
    video = VideoWriter(env, out)
    result = rollout(env, actor, kp, int(seconds / env.step_dt), video)
    video.close()
    env.close()
    report(result)
