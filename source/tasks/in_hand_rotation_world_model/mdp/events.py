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

"""Start-state reset, palm tilt and servo randomization events."""

import numpy as np
import torch
from mjlab.managers import ManagerTermBase, SceneEntityCfg
from mjlab.managers.event_manager import requires_model_fields

from ..config.hand import FIXED_WRIST_POSE_W, JOINT_NAMES

def load_start_states(path, device, dtype=torch.float32) -> dict[str, torch.Tensor]:
    """Load the start states (start_q_hand, start_ball_pos, start_ball_quat, start_frame) of a task data file."""
    with np.load(path) as f:
        return {key: torch.as_tensor(f[f"start_{key}"].reshape(len(f[f"start_{key}"]), -1), dtype=dtype,
                                     device=device) for key in ("q_hand", "ball_pos", "ball_quat", "frame")}


def write_start_state(env, env_ids, q, ball_pos, ball_quat, start, command_name="reference"):
    """Place envs at a clip step with the given hand and ball state."""
    env.command_manager.get_term(command_name).begin(env_ids, start)
    robot, ball = env.scene["robot"], env.scene["ball"]
    origin = env.scene.env_origins[env_ids]
    wrist = torch.tensor(FIXED_WRIST_POSE_W, device=env.device).repeat(len(env_ids), 1)
    wrist[:, :3] += origin
    robot.write_mocap_pose_to_sim(wrist, env_ids=env_ids)
    joints = robot.find_joints(JOINT_NAMES, preserve_order=True)[0]
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=joints, env_ids=env_ids)
    root = torch.cat((ball_pos + origin, ball_quat, torch.zeros(len(env_ids), 6, device=env.device)), -1)
    ball.write_root_state_to_sim(root, env_ids=env_ids)


class reset_from_start_states(ManagerTermBase):
    """Reset the hand and ball from recorded start states."""

    def __init__(self, cfg, env):
        super().__init__(env)
        states = load_start_states(cfg.params["path"], env.device)
        self.q, self.ball_pos, self.ball_quat = states["q_hand"], states["ball_pos"], states["ball_quat"]
        self.frame = states["frame"].squeeze(-1)
        with np.load(cfg.params["path"]) as f:
            self.ratio = 1.0 / (env.step_dt * float(f["fps_in"]))  # start frames are retargeted-clip frames
        self.preset = None  # (start state indices, clip steps) for the next reset instead of drawn ones

    def __call__(self, env, env_ids, path, command_name="reference", drop: float = 0.0):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        motion = env.command_manager.get_term(command_name)
        if self.preset is not None:
            k, start = self.preset
        else:
            drawn = motion.draw_start(env_ids)
            k = torch.randint(len(self.q), (len(env_ids),), device=env.device)
            frame = self.frame[k]
            start = torch.where(frame >= 0, torch.round(frame * self.ratio).long(), drawn).clamp(max=motion.length - 2)
        pos = self.ball_pos[k]
        if drop > 0:
            pos[:, 2] += drop * torch.rand(len(env_ids), device=env.device)
        write_start_state(env, env_ids, self.q[k], pos, self.ball_quat[k], start, command_name)


class palm_tilt(ManagerTermBase):
    """Constant sideways pull on the ball per episode, standing in for a palm tilted by up to tilt_max_deg."""

    def __init__(self, cfg, env):
        super().__init__(env)
        ball = env.scene["ball"]
        self.body = int(ball.indexing.body_ids[0])
        self.g = float(np.linalg.norm(env.sim.mj_model.opt.gravity))
        self.pull = torch.zeros(env.num_envs, 3, device=env.device)
        self.tilt_max = np.radians(float(cfg.params["tilt_max_deg"]))

    def reset(self, env_ids=None):
        i = slice(None) if env_ids is None else env_ids
        k = self.pull[i].shape[0]
        if k == 0:
            return
        mass = self._env.sim.model.body_mass[i, self.body] if self._env.sim.model.body_mass.ndim == 2 \
            else self._env.sim.model.body_mass[self.body].expand(k)
        heading = 2 * np.pi * torch.rand(k, device=self.device)
        size = mass * self.g * torch.sin(self.tilt_max * torch.rand(k, device=self.device))
        self.pull[i] = torch.stack((size * torch.cos(heading), size * torch.sin(heading), torch.zeros_like(size)), -1)

    def __call__(self, env, env_ids, tilt_max_deg):
        env.scene["ball"].write_external_wrench_to_sim(self.pull[:, None], torch.zeros_like(self.pull)[:, None],
                                                       env_ids=None)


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
