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

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv

from . import REPO_ROOT
from .config import TASKS
from .config.sim2real import sim2real_config, write_sim2real
from .config.task_spec import TaskSpec
from .play import VideoWriter, make_play_cfg, set_kp
from .config.ball import ball_radius
from .config.hand import FIRMWARE_KP
from .mdp.events import load_start_states
from .training.networks import Actor
from .training.policy import load_actor

DEPLOY_FORMAT = "hx5_wm"  # read by deploy_dex.py


@torch.inference_mode()
def export_run_policy(spec: TaskSpec, checkpoint: Path, run_dir: Path, *, kp=FIRMWARE_KP):
    """Export a deterministic, normalized actor. Validate both files before publishing."""
    import onnx
    from onnx.reference import ReferenceEvaluator

    args = json.loads((run_dir / "args.json").read_text())
    if TASKS.get(args.get("task")) != spec:
        raise ValueError(f"Training task in {run_dir}/args.json does not match the requested task")
    config = sim2real_config(spec, args, kp)
    config["checkpoint"] = checkpoint.name
    actor = load_actor(checkpoint)
    if (actor.obs_dim != sum(config["observations"]["widths"].values())
            or actor.act_dim != len(config["policy_joints"])):
        raise ValueError("Actor dimensions do not match the HX5 observation and joint layout")

    # Export only deterministic inference. The observation normalizer stays inside the graph.
    policy = torch.nn.Sequential(actor.norm, actor.net, torch.nn.Tanh()).eval()
    example = torch.zeros(1, actor.obs_dim)
    with TemporaryDirectory(dir=run_dir) as tmp:
        stage = Path(tmp)
        pt, graph = stage / "policy.pt", stage / "policy.onnx"
        torch.jit.trace(policy, example).save(str(pt))
        torch.onnx.export(policy, (example,), str(graph), dynamo=False, opset_version=18,
                          input_names=["observations"], output_names=["actions"],
                          dynamic_axes={"observations": {0: "batch"}, "actions": {0: "batch"}})
        model = onnx.load(graph)
        onnx.checker.check_model(model, full_check=True)
        engine, compiled = ReferenceEvaluator(model), torch.jit.load(str(pt))
        generator = torch.Generator().manual_seed(7)
        for batch in (1, 8):
            obs = torch.randn(batch, actor.obs_dim, generator=generator)
            expected = actor(obs)
            torch.testing.assert_close(compiled(obs), expected, rtol=1e-5, atol=1e-5)
            actual, = engine.run(["actions"], {"observations": obs.numpy()})
            np.testing.assert_allclose(actual, expected.numpy(), atol=1e-5, rtol=1e-5)

        write_sim2real(stage / "sim2real.yaml", config)
        exported = run_dir / "exported"
        exported.mkdir(exist_ok=True)
        params = run_dir / "params"
        params.mkdir(exist_ok=True)
        for file in (pt, graph):
            file.replace(exported / file.name)
        (stage / "sim2real.yaml").replace(params / "sim2real.yaml")
    print(f"[HX5] Saved {exported}/policy.pt, policy.onnx and {params}/sim2real.yaml", flush=True)


class NumpyPolicy:
    """Float64 numpy copy of the actor, as the deployment node runs it."""

    def __init__(self, actor: Actor):
        linear = [m for m in actor.net if isinstance(m, torch.nn.Linear)]
        if any(not isinstance(m, (torch.nn.Linear, torch.nn.ELU)) for m in actor.net):
            raise ValueError("only Linear + ELU actors can be exported")
        to_np = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
        self.weights = [to_np(m.weight) for m in linear]
        self.biases = [to_np(m.bias) for m in linear]
        self.mean = to_np(actor.norm.mean)
        self.std = np.sqrt(to_np(actor.norm.var) + actor.norm.eps)

    def __call__(self, obs):
        h = (obs - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        return np.tanh(h)


class Deployment:
    """Deployment data read from a play environment."""

    def __init__(self, spec: TaskSpec, policy: NumpyPolicy):
        self.spec, self.policy = spec, policy
        env = self.make_env(1, 1.0)
        robot = env.scene["robot"]
        motion = env.command_manager.get_term("reference")
        action = env.action_manager.get_term("finger_offset")
        self.joints = action.joint_ids.tolist()
        self.joint_names = list(action.cfg.joint_names)
        self.scale, self.alpha = float(action.cfg.scale), float(action.cfg.alpha)
        self.clip = (-self.scale, self.scale)  # |scale * action| never exceeds scale
        self.q_default = robot.data.default_joint_pos[0, self.joints].numpy().astype(np.float64)
        limits = robot.data.joint_pos_limits[0, self.joints].numpy().astype(np.float64)
        self.lo, self.hi = limits[:, 0], limits[:, 1]
        self.dt = float(env.step_dt)
        self.spin_target = float(env.reward_manager.get_term_cfg("spin").params["target"])

        length = motion.length
        saved = motion.t.clone()
        self.cmd = np.stack([self._command_at(motion, s) for s in range(length)])
        motion.t[:] = saved
        env.close()

        with np.load(spec.data) as f:
            self.loop_a, self.loop_b = int(f["loop_a"]), int(f["loop_b"])
        period = self.loop_b - self.loop_a
        seam = np.abs(self.cmd[self.loop_b] - self.cmd[self.loop_a]).max()
        print(f"clip {length} steps, repeating section {self.loop_a}-{self.loop_b} ({period * self.dt:.1f} s), "
              f"seam error {seam:.4f}")

        self.start = load_start_states(spec.data, "cpu", torch.float64)  # saved in the npz as is

    @staticmethod
    def _command_at(motion, step):
        motion.t[0] = step
        return motion.command[0].numpy().astype(np.float64)

    def make_env(self, n, seconds):
        """Return a play environment whose episodes run past the clip end."""
        cfg = make_play_cfg(self.spec, n, seconds, seed=0)
        cfg.terminations.pop("clip_end")
        return ManagerBasedRlEnv(cfg, device="cpu")

    def wrap(self, s):
        """Wrap clip steps into the repeating section."""
        return np.where(s >= self.loop_b, self.loop_a + (s - self.loop_a) % (self.loop_b - self.loop_a), s)

    def place(self, env, ks, starts, kp):
        """Reset the envs into start states at the given clip steps."""
        reset = env.event_manager.get_term_cfg("reset").func
        reset.preset = (torch.as_tensor(ks), torch.as_tensor(starts, dtype=torch.long))
        env.reset()
        reset.preset = None
        set_kp(env, kp)

    def rollout(self, env, ks, starts, steps, kp, check=False, frame_cb=None):
        """Run the numpy deployment computation in the simulator."""
        n = env.num_envs
        self.place(env, ks, starts, kp)
        robot, ball = env.scene["robot"], env.scene["ball"]
        motion = env.command_manager.get_term("reference")
        action = env.action_manager.get_term("finger_offset")
        nj = len(self.joints)
        r, last = np.zeros((n, nj)), np.zeros((n, nj))
        alive, life, wz = np.ones(n, bool), np.full(n, steps), []
        obs_env = None
        for t in range(steps):
            s = self.wrap(np.asarray(starts) + t)
            motion.t[:] = torch.as_tensor(s, dtype=torch.long)
            q = robot.data.joint_pos[:, self.joints].numpy().astype(np.float64)
            qd = robot.data.joint_vel[:, self.joints].numpy().astype(np.float64)
            c = self.cmd[s]
            obs = np.concatenate([c, q - self.q_default, qd, last], -1)
            a = self.policy(obs)
            r = self.alpha * np.clip(self.scale * a, *self.clip) + (1 - self.alpha) * r
            target = c[:, :nj] + r
            last = a
            if check and obs_env is not None:
                assert np.abs(obs - obs_env).max() < 1e-4, f"observation differs at step {t}"
            out, _, term, _, _ = env.step(torch.as_tensor(a, dtype=torch.float32))
            obs_env = out["policy"].numpy().astype(np.float64)
            term = term.numpy()
            if check and not term.any():
                assert np.abs(action.target.numpy() - target).max() < 1e-4, f"target differs at step {t}"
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
             act_scale=dep.scale, res_clip=np.array(dep.clip), act_alpha=dep.alpha, vel_scale=1.0,
             joint_names=np.array(dep.joint_names), sim_joint_names=np.array(dep.joint_names),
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
    body = int(env.scene["ball"].indexing.body_ids[0])
    radius = ball_radius(env.sim.mj_model)

    def dots(renderer, data):
        rot, pos = data.xmat[body].reshape(3, 3), data.xpos[body]
        for direction, rgba in BALL_DOTS:
            if renderer.scene.ngeom >= renderer.scene.maxgeom:
                break
            mujoco.mjv_initGeom(renderer.scene.geoms[renderer.scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                                np.array([0.007, 0, 0]), pos + rot @ (np.array(direction, float) * radius),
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
