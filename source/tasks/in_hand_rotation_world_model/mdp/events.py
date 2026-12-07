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
#
# Additional notices:
# The ball disturbance extends the object wrench event of wuji-technology/wuji-mjlab
# (tasks/pen_spin), licensed under the Apache License 2.0.
# See THIRD_PARTY_LICENSES.md for details.

"""Start-state reset, ball disturbance and servo randomization events."""

import numpy as np
import torch
from mjlab.managers import ManagerTermBase, SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields
from wuji_mjlab.tasks.pen_spin.mdp.events import _reference_joint_ids, apply_object_disturbance_wrench

START_STATE_FPS = 30.0


def load_start_states(paths, device, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Load and concatenate start-state files."""
    keys = ("q_hand", "ball_pos", "ball_quat", "frame")
    parts = {key: [] for key in keys}
    for path in paths:
        with np.load(path) as f:
            for key in keys:
                parts[key].append(f[key].reshape(len(f[key]), -1))
    return {key: torch.as_tensor(np.concatenate(parts[key]), dtype=dtype, device=device) for key in keys}


def write_start_state(env, env_ids, q, ball_pos, ball_quat, start, command_name="motion"):
    """Place envs at a clip step with the given hand and ball state."""
    motion = env.command_manager.get_term(command_name)
    motion.time_steps[env_ids] = start
    motion._episode_start_steps[env_ids] = start
    robot, ball = env.scene["robot"], env.scene["object"]
    robot.write_mocap_pose_to_sim(motion.wrist_pose_w[env_ids], env_ids=env_ids)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=_reference_joint_ids(robot, motion, device=env.device),
                                   env_ids=env_ids)
    root = torch.cat((ball_pos + env.scene.env_origins[env_ids], ball_quat,
                      torch.zeros(len(env_ids), 6, device=env.device)), -1)
    ball.write_root_state_to_sim(root, env_ids=env_ids)


class reset_from_start_states(ManagerTermBase):
    """Reset the hand and ball from recorded start states."""

    def __init__(self, cfg, env):
        super().__init__(env)
        states = load_start_states(cfg.params["paths"], env.device)
        self.q, self.ball_pos, self.ball_quat = states["q_hand"], states["ball_pos"], states["ball_quat"]
        self.frame = states["frame"].squeeze(-1)
        self.ratio = 1.0 / (env.step_dt * START_STATE_FPS)

    def __call__(self, env, env_ids, paths, command_name="motion", drop: float = 0.0):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        motion = env.command_manager.get_term(command_name)
        motion.prepare_reset(env_ids)
        k = torch.randint(len(self.q), (len(env_ids),), device=env.device)
        frame = self.frame[k]
        start = torch.where(frame >= 0, torch.round(frame * self.ratio).long(), motion.time_steps[env_ids])
        start = torch.minimum(start, motion.trajectory_lengths[env_ids] - 2)
        pos = self.ball_pos[k]
        if drop > 0:
            pos[:, 2] += drop * torch.rand(len(env_ids), device=env.device)
        write_start_state(env, env_ids, self.q[k], pos, self.ball_quat[k], start, command_name)


class ball_disturbance(apply_object_disturbance_wrench):
    """Pen-spin wrench pulses plus a constant palm-tilt force on the ball."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._env = env
        self._tilt_max = float(cfg.params.get("tilt_max_deg", 0.0))
        self._tilt = torch.zeros_like(self._force)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = (torch.arange(self._num_envs, device=self._device) if env_ids is None
               else torch.as_tensor(env_ids, device=self._device).long().flatten())
        if ids.numel() == 0 or self._tilt_max <= 0:
            return
        n = ids.numel()
        tilt = torch.deg2rad(torch.rand(n, device=self._device) * self._tilt_max)
        heading = torch.rand(n, device=self._device) * 2 * np.pi
        magnitude = self._selected_body_field(self._env, ids, "body_mass") * self._gravity_mag * torch.sin(tilt)[:, None]
        force = torch.zeros(n, self._num_bodies, 3, device=self._device)
        force[..., 0] = magnitude * torch.cos(heading)[:, None]
        force[..., 1] = magnitude * torch.sin(heading)[:, None]
        self._tilt[ids] = force

    def __call__(self, env, env_ids, *, tilt_max_deg: float = 0.0, **kwargs):
        super().__call__(env, env_ids, **kwargs)
        if self._tilt_max <= 0:
            return
        warm = (env.episode_length_buf.float() * float(env.step_dt) < float(kwargs["warmup_time_s"]))[:, None, None]
        force = torch.where(warm, torch.zeros_like(self._force), self._force) + self._tilt
        torque = torch.where(warm, torch.zeros_like(self._torque), self._torque)
        asset_cfg = kwargs["asset_cfg"]
        env.scene[asset_cfg.name].write_external_wrench_to_sim(force, torque, env_ids=None, body_ids=asset_cfg.body_ids)


@requires_model_fields("dof_frictionloss", "dof_damping")
def bam_gain_voltage(env, env_ids, asset_cfg=SceneEntityCfg("robot"), kp_range=(0.6, 1.6), vin_range=(0.85, 1.5)):
    """Randomize the BAM firmware P gain around the training gain and the supply voltage per env at startup."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    kp = kp_range[0] + (kp_range[1] - kp_range[0]) * torch.rand(n, 1, device=env.device)
    vin = vin_range[0] + (vin_range[1] - vin_range[0]) * torch.rand(n, 1, device=env.device)
    if not hasattr(env, "servo_scale"):
        env.servo_scale = torch.ones(env.num_envs, 2, device=env.device)
    env.servo_scale[env_ids] = torch.cat([kp, vin], -1)
    for actuator in env.scene[asset_cfg.name].actuators:
        actuator.set_gains(env_ids, kp_scale=kp * actuator.default_kp_scale[env_ids])
        actuator.vin_tensor[env_ids] = actuator.cfg.vin * vin
