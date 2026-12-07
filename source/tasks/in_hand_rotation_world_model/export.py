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

"""Export a trained actor to a numpy deployment file for the real hand."""

import os

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv

from . import REPO_ROOT
from .config.task_spec import TaskSpec
from .play import VideoWriter, make_play_cfg, set_kp
from .hand import BALL_RADIUS_M, FIRMWARE_KP, REAL_JOINT_NAMES
from .mdp.events import load_start_states, write_start_state
from .policy import NumpyPolicy, load_actor

DEPLOY_FORMAT = "hx5_wm"  # read by deploy_dex.py


class Deployment:
    """Deployment data read from a play environment."""

    def __init__(self, spec: TaskSpec, policy: NumpyPolicy):
        self.spec, self.policy = spec, policy
        env = self.make_env(1, 1.0)
        robot = env.scene["robot"]
        motion = env.command_manager.get_term("motion")
        action = env.action_manager.get_term("joint_pos")
        self.joints = robot.find_joints(list(motion.cfg.joint_names), preserve_order=True)[0]
        self.joint_names = list(motion.cfg.joint_names)
        scale = action._scale
        if torch.is_tensor(scale):
            if not torch.allclose(scale, scale.reshape(-1)[0]):
                raise ValueError("per-joint action scales are not supported")
            scale = scale.reshape(-1)[0]
        self.scale, self.clip, self.alpha = float(scale), tuple(action.cfg.residual_clip), float(action.cfg.alpha)
        self.q_default = robot.data.default_joint_pos[0, self.joints].numpy().astype(np.float64)
        limits = robot.data.joint_pos_limits[0, self.joints].numpy().astype(np.float64)
        self.lo, self.hi = limits[:, 0], limits[:, 1]
        self.dt = float(env.step_dt)
        self.spin_target = float(env.reward_manager.get_term_cfg("spin").params["target"])

        length = int(motion.trajectory_lengths[0])
        self.cmd = np.zeros((length, motion.command.shape[-1]))
        saved = motion.time_steps.clone()
        for s in range(length):
            motion.time_steps[0] = s
            self.cmd[s] = motion.command[0].numpy()
        motion.time_steps[:] = saved
        env.close()

        meta = np.load(spec.motion_dir / "meta.npz")
        period = int(round((int(meta["loop_b"]) - int(meta["loop_a"])) / float(meta["fps_in"]) * float(meta["hz"])))
        seam, period = min(
            (np.abs(self.cmd[length - 1 - p:length - 1] - self.cmd[length - 1 - 2 * p:length - 1 - p]).max(), p)
            for p in range(period - 3, period + 4))
        self.loop_b = length - 2
        self.loop_a = self.loop_b - period
        print(f"clip {length} steps, repeating section {self.loop_a}-{self.loop_b} ({period * self.dt:.1f} s), "
              f"seam error {seam:.4f}")

        self.start = load_start_states(spec.start_states, "cpu", torch.float64)  # saved in the npz as is

    def make_env(self, n, seconds):
        """Return a play environment whose episodes run past the clip end."""
        cfg = make_play_cfg(self.spec, n, seconds, seed=0)
        cfg.terminations.pop("reference_end")
        return ManagerBasedRlEnv(cfg, device="cpu")

    def wrap(self, s):
        """Wrap clip steps into the repeating section."""
        return np.where(s >= self.loop_b, self.loop_a + (s - self.loop_a) % (self.loop_b - self.loop_a), s)

    def place(self, env, ks, starts, kp):
        """Place the envs in start states at the given clip steps."""
        env.reset()
        ks = torch.as_tensor(ks)
        write_start_state(env, torch.arange(env.num_envs), self.start["q_hand"][ks].float(),
                          self.start["ball_pos"][ks].float(), self.start["ball_quat"][ks].float(),
                          torch.as_tensor(starts, dtype=env.command_manager.get_term("motion").time_steps.dtype))
        action = env.action_manager.get_term("joint_pos")
        action._processed_actions[:] = 0
        action._raw_actions[:] = 0
        env.sim.forward()
        env.scene.update(0.0)
        set_kp(env, kp)

    def rollout(self, env, ks, starts, steps, kp, check=False, frame_cb=None):
        """Run the numpy deployment computation in the simulator."""
        n = env.num_envs
        self.place(env, ks, starts, kp)
        robot, ball = env.scene["robot"], env.scene["object"]
        motion = env.command_manager.get_term("motion")
        action = env.action_manager.get_term("joint_pos")
        r, last = np.zeros((n, 20)), np.zeros((n, 20))
        alive, life, wz = np.ones(n, bool), np.full(n, steps), []
        obs_env = None
        for t in range(steps):
            s = self.wrap(np.asarray(starts) + t)
            motion.time_steps[:] = torch.as_tensor(s, dtype=motion.time_steps.dtype)
            q = robot.data.joint_pos[:, self.joints].numpy().astype(np.float64)
            qd = robot.data.joint_vel[:, self.joints].numpy().astype(np.float64)
            c = self.cmd[s]
            obs = np.concatenate([c, q - self.q_default, 0.25 * qd, last], -1)
            a = self.policy(obs)
            r = self.alpha * np.clip(self.scale * a, *self.clip) + (1 - self.alpha) * r
            target = c[:, :20] + r
            last = a
            if check and obs_env is not None:
                assert np.abs(obs - obs_env).max() < 1e-4, f"observation differs at step {t}"
            out, _, term, _, _ = env.step(torch.as_tensor(a, dtype=torch.float32))
            obs_env = out["policy"].numpy().astype(np.float64)
            term = term.numpy()
            if check and not term.any():
                assert np.abs(action._targets.numpy() - target).max() < 1e-4, f"target differs at step {t}"
            fell = term & alive
            life = np.where(fell, t + 1, life)
            alive &= ~fell
            wz.append(np.where(alive, ball.data.root_link_ang_vel_w[:, 2].numpy(), np.nan))
            if frame_cb is not None:
                frame_cb(env, t)
            if check and not alive.all():
                break
        return alive, life, np.nanmean(np.array(wz)[10:], 0)


def export(spec: TaskSpec, checkpoint, out, candidates=24, kp=FIRMWARE_KP, check_s=20.0, video_s=60.0, start=None):
    """Export a checkpoint; start=(state, step) skips the candidate search."""
    out = os.path.expanduser(out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    actor = load_actor(checkpoint)
    policy = NumpyPolicy(actor)
    x = torch.randn(7, actor.obs_dim)
    with torch.no_grad():
        assert np.allclose(policy(x.numpy().astype(np.float64)), actor(x).numpy(), atol=1e-4), "numpy != torch"
    dep = Deployment(spec, policy)
    steps = int(check_s / dep.dt)

    if start is None:
        rng = np.random.default_rng(0)
        generic = np.nonzero(dep.start["frame"].numpy().ravel() < 0)[0]
        pool = generic if len(generic) else np.arange(len(dep.start["q_hand"]))
        ks = rng.choice(pool, size=candidates, replace=len(pool) < candidates)
        starts = rng.integers(0, dep.loop_b - 1, size=candidates)
        env = dep.make_env(candidates, check_s + 5)
        alive, _, wz = dep.rollout(env, ks, starts, steps, kp)
        env.close()
        best = min(range(candidates), key=lambda i: (not alive[i], abs(wz[i] - dep.spin_target)))
        print(f"held {alive.mean():.0%} of {candidates} starts")
        start = (int(ks[best]), int(starts[best]))
    k, s0 = start
    print(f"start: state {k}, clip step {s0}")

    env = dep.make_env(1, check_s + 5)
    for name, s in (("chosen start", s0), ("across the wrap", dep.loop_b - 250)):
        alive, life, wz = dep.rollout(env, np.array([k]), np.array([s]), steps, kp, check=True)
        print(f"deployment == simulator for {int(life[0])} steps from the {name} (held {bool(alive[0])}, "
              f"spin {wz[0]:+.2f})")
    env.close()

    np.savez(out, **{f"W{i}": w for i, w in enumerate(policy.weights)}, **{f"B{i}": b for i, b in enumerate(policy.biases)},
             n_layers=len(policy.weights), obs_mean=policy.mean, obs_std=policy.std, obs_eps=0.0, cmd=dep.cmd,
             loop_a=dep.loop_a, loop_b=dep.loop_b, s0=s0, q_default=dep.q_default, lo=dep.lo, hi=dep.hi,
             q_start=dep.start["q_hand"][k].numpy(), ball_pos=dep.start["ball_pos"][k].numpy(), cache_k=k, ctrl_dt=dep.dt,
             act_scale=dep.scale, res_clip=np.array(dep.clip), act_alpha=dep.alpha, vel_scale=0.25,
             joint_names=np.array(REAL_JOINT_NAMES), sim_joint_names=np.array(dep.joint_names),
             spin_target=dep.spin_target, bam_kp=kp, actor=os.path.basename(checkpoint), algo=DEPLOY_FORMAT,
             mjcf=os.path.relpath(spec.hand_xml, REPO_ROOT))
    print("saved", out)
    if video_s > 0:
        _video(dep, out, k, s0, kp, video_s)


BALL_DOTS = (((1, 0, 0), (0.9, 0.1, 0.1, 1)), ((-1, 0, 0), (0.9, 0.1, 0.1, 1)), ((0, 1, 0), (0.1, 0.3, 0.9, 1)),
             ((0, -1, 0), (0.1, 0.3, 0.9, 1)), ((0, 0, 1), (1, 1, 1, 1)), ((0, 0, -1), (1, 1, 1, 1)))


def _video(dep, out, k, s0, kp, seconds):
    import mujoco

    env = dep.make_env(1, seconds + 5)
    body = int(env.scene["object"].indexing.body_ids[0])

    def dots(renderer, data):
        rot, pos = data.xmat[body].reshape(3, 3), data.xpos[body]
        for direction, rgba in BALL_DOTS:
            if renderer.scene.ngeom >= renderer.scene.maxgeom:
                break
            mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.007, 0, 0]), pos + rot @ (np.array(direction, float) * BALL_RADIUS_M),
                                np.eye(3).flatten(), np.array(rgba, np.float32))
            renderer.scene.ngeom += 1

    base = os.path.splitext(out)[0]
    path = f"{base}_sim{seconds:.0f}.mp4"
    video = VideoWriter(env, path, overlay=dots, first_frame_png=base + "_start.png")
    _, life, wz = dep.rollout(env, np.array([k]), np.array([s0]), int(seconds / dep.dt), kp, frame_cb=video)
    video.close()
    env.close()
    print(f"video {path}: held {life[0] * dep.dt:.1f} s, spin {wz[0]:+.2f}")


def main(argv):
    """Run the export command."""
    from .cli import main as cli_main

    cli_main("export", argv)
