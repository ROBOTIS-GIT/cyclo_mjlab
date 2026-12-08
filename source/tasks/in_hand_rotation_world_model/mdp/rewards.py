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

"""Tennis-ball spin rewards, shared with the world model."""

import torch
from mjlab.managers import ManagerTermBase
from mjlab.utils.lab_api.math import quat_apply_inverse

from ..hand import BALL_RADIUS_M, FINGERS, JOINT_NAMES, LINK_NAMES, TIP_LINKS, link_collision_prefix, link_index
from .reference import palm_frame

SPIN_TARGET = -0.65  # rad/s
BALL_SIGMA = 0.03  # m
OVERSPEED = 1.2
LOST_DIST = 0.06  # m
STEADY_TAU = 0.15  # s
STEADY_WARM_S = 0.5  # s
SMOOTH_SIGMA = 0.5 * torch.pi / 180.0  # rad
SMOOTH_WARM = 3  # steps

JOINT_SIGMA = 0.12  # rad
LINK_SIGMA = 0.02  # m

TIP_LINK_IDX = (4, 8, 12, 16, 20)
TIP_OFFSET = (0.0528, 0.0339, 0.0347, 0.0343, 0.0328)  # m
CONTACT_MARGIN, CONTACT_WIDTH = 0.0015, 0.001  # m
CONTACT_TARGET = (0.8, 0.5, 0.5, 0.5, 0.0)
CONTACT_TAU = 1.0  # s
NEAR_SCALE = 0.015  # m
W_MISSING = -4.0
W_NEAR = 1.2


def smooth_terms(r, r1, r2):
    """Return the second-difference penalty of the residual."""
    return ((r - 2 * r1 + r2) / SMOOTH_SIGMA).square().mean(-1)


_CONSTANTS = {}


def _constant(values, device):
    """Return a cached tensor of a tuple constant."""
    key = (values, str(device))
    if key not in _CONSTANTS:
        _CONSTANTS[key] = torch.tensor(values, device=device)
    return _CONSTANTS[key]


def spin_terms(wz, target=SPIN_TARGET, allow=OVERSPEED):
    """Return the spin reward and the overspeed penalty."""
    sign = 1.0 if target >= 0 else -1.0
    return ((sign * wz).clamp(-abs(target), abs(target)) / abs(target),
            ((sign * wz - allow * abs(target)) / abs(target)).clamp(0.0, 2.0))


def steady_terms(wz, ema, warm, dt, target=SPIN_TARGET):
    """Return the steady-spin penalty and the updated spin EMA."""
    a = dt / max(STEADY_TAU, dt)
    ema = (1 - a) * ema + a * wz
    return (((ema - target) / abs(target)).square()).clamp(max=4.0) * warm, ema


def collision_ids(sensor):
    """Return the sensor indices of finger links 2 to 4."""
    names = [n.split("/")[-1] for n in sensor.primary_names]
    return [geom_index(names, link_index(f, j)) for f in range(1, FINGERS + 1) for j in (2, 3, 4)]


def geom_index(names, k):
    """Return the position of the collision geom of HX5 link k in a list of geom names."""
    (i,) = [i for i, n in enumerate(names) if n.startswith(link_collision_prefix(k))]
    return i


def contact_terms(tip_dist, ema, dt):
    """Return the fingertip contact reward and the updated contact EMA."""
    offset, target = _constant(TIP_OFFSET, tip_dist.device), _constant(CONTACT_TARGET, tip_dist.device)
    contact = torch.sigmoid((offset + CONTACT_MARGIN - tip_dist) / CONTACT_WIDTH)
    a = dt / CONTACT_TAU
    ema = (1 - a) * ema + a * contact
    near = torch.exp(-torch.relu(tip_dist - offset) / NEAR_SCALE)
    reward = W_MISSING * torch.relu(target - ema).sum(-1) + W_NEAR * (near * (ema < target).float()).sum(-1)
    return reward, ema


def bounce_terms(vz):
    """Return the vertical ball speed penalty."""
    return (vz / 0.1).square().clamp(max=4.0)


def axis_terms(wx, wy):
    """Return the sideways rolling penalty from the horizontal angular velocity."""
    return (wx.square() + wy.square()).clamp(max=4.0)


def joint_terms(q, q_ref):
    """Return the joint tracking reward."""
    return torch.exp(-((q - q_ref) / JOINT_SIGMA).square()).mean(-1)


def link_terms(links, links_ref):
    """Return the link position tracking reward."""
    return torch.exp(-((links - links_ref).norm(dim=-1) / LINK_SIGMA).square()).mean(-1)


def action_rate_terms(a, a1):
    """Return the squared first difference of the policy action (mjlab action_rate_l2)."""
    return (a - a1).square().sum(-1)


def action_acc_terms(a, a1, a2):
    """Return the squared second difference of the policy action (mjlab action_acc_l2)."""
    return (a - 2 * a1 + a2).square().sum(-1)


def in_palm(env, points_w):
    """Express world points (N, ..., 3) in the palm frame."""
    pos, quat = palm_frame(env.scene["robot"])
    shape = points_w.shape
    flat = (points_w.reshape(shape[0], -1, 3) - pos[:, None])
    return quat_apply_inverse(quat[:, None].expand(-1, flat.shape[1], -1), flat).reshape(shape)


def ball_error(env, command_name="reference"):
    pos = in_palm(env, env.scene["ball"].data.root_link_pos_w)
    return torch.linalg.norm(pos - env.command_manager.get_term(command_name).ball_ref[:, :3], dim=-1)


def ball_position(env, sigma: float = BALL_SIGMA, command_name: str = "reference"):
    return torch.exp(-(ball_error(env, command_name) / sigma).square())


def _spin_z(env):
    return env.scene["ball"].data.root_link_ang_vel_w[:, 2]


def spin(env, target: float = SPIN_TARGET):
    return spin_terms(_spin_z(env), target)[0]


def overspeed(env, target: float = SPIN_TARGET, allow: float = OVERSPEED):
    return spin_terms(_spin_z(env), target, allow)[1]


def bounce(env):
    return bounce_terms(env.scene["ball"].data.root_link_lin_vel_w[:, 2])


def spin_axis(env):
    """Penalize rolling about the horizontal axes."""
    w = env.scene["ball"].data.root_link_ang_vel_w
    return axis_terms(w[:, 0], w[:, 1])


class steady_spin(ManagerTermBase):
    """Penalize a fast spin EMA away from the target."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.ema = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.ema[env_ids if env_ids is not None else slice(None)] = 0.0

    def __call__(self, env, target: float = SPIN_TARGET):
        warm = (env.episode_length_buf.float() * env.step_dt > STEADY_WARM_S).float()
        penalty, self.ema = steady_terms(_spin_z(env), self.ema, warm, env.step_dt, target)
        return penalty


class ball_contact(ManagerTermBase):
    """Reward the fingertip contact shares."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.target = torch.tensor(CONTACT_TARGET, device=env.device)
        self.ema = self.target.repeat(env.num_envs, 1)
        robot = env.scene["robot"]
        self.ids = torch.tensor([robot.body_names.index(n) for n in TIP_LINKS],
                                device=env.device)

    def reset(self, env_ids=None):
        self.ema[env_ids if env_ids is not None else slice(None)] = self.target

    def __call__(self, env):
        tip = env.scene["robot"].data.body_link_pos_w[:, self.ids]
        ball = env.scene["ball"].data.root_link_pos_w
        reward, self.ema = contact_terms((tip - ball[:, None]).norm(dim=-1) - BALL_RADIUS_M, self.ema, env.step_dt)
        return reward


class joint_tracking(ManagerTermBase):
    """Reward the hand joints for following the reference."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene["robot"]
        self.ids = torch.tensor(robot.find_joints(JOINT_NAMES, preserve_order=True)[0], device=env.device)

    def __call__(self, env):
        q = env.scene["robot"].data.joint_pos[:, self.ids]
        return joint_terms(q, env.command_manager.get_term("reference").q_ref)


class link_tracking(ManagerTermBase):
    """Reward the hand links for following the reference positions in the palm frame."""

    def __init__(self, cfg, env):
        super().__init__(env)
        robot = env.scene["robot"]
        self.ids = torch.tensor([robot.body_names.index(n) for n in LINK_NAMES], device=env.device)

    def __call__(self, env):
        links = in_palm(env, env.scene["robot"].data.body_link_pos_w[:, self.ids])
        return link_terms(links, env.command_manager.get_term("reference").links_ref)


class residual_smooth(ManagerTermBase):
    """Penalize the second difference of the executed residual."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.action = env.action_manager.get_term("finger_offset")
        self.r1 = torch.zeros_like(self.action.offset)
        self.r2 = torch.zeros_like(self.r1)

    def reset(self, env_ids=None):
        i = env_ids if env_ids is not None else slice(None)
        self.r1[i] = 0.0
        self.r2[i] = 0.0

    def __call__(self, env):
        r = self.action.offset
        out = smooth_terms(r, self.r1, self.r2) * (env.episode_length_buf >= SMOOTH_WARM).float()
        self.r2, self.r1 = self.r1, r.clone()
        return out


class finger_self_collision(ManagerTermBase):
    """Count the finger links touching another part of the hand."""

    def __init__(self, cfg, env):
        super().__init__(env)
        self.sensor = env.scene["self_touch"]
        self.ids = torch.tensor(collision_ids(self.sensor), device=env.device)

    def __call__(self, env):
        return (self.sensor.data.found[:, self.ids] > 0).float().sum(-1)


def ball_lost(env, threshold: float = LOST_DIST, command_name: str = "reference") -> torch.Tensor:
    return ball_error(env, command_name) > threshold


def clip_end(env, command_name: str = "reference") -> torch.Tensor:
    motion = env.command_manager.get_term(command_name)
    return motion.t + 1 >= motion.length


def diverged(env, limit_m: float = 3.0, limit_v: float = 80.0) -> torch.Tensor:
    """Non-finite physics or a ball or joint running away."""
    data, ball = env.sim.data, env.scene["ball"].data
    bad = ~(torch.isfinite(data.qpos).all(-1) & torch.isfinite(data.qvel).all(-1))
    far = ((ball.root_link_pos_w - env.scene.env_origins).abs() > limit_m).any(-1)
    fast = (ball.root_link_lin_vel_w.abs() > limit_v).any(-1) | (env.scene["robot"].data.joint_vel.abs() > limit_v).any(-1)
    return bad | far | fast
