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
# The task interface follows Msornerrrr/in-hand-rotation-mjlab
# (world_model/gear_yaw.py) and uses its world model, actor and replay modules,
# licensed under the Apache License 2.0. See THIRD_PARTY_LICENSES.md for details.

"""InHandRotationWorldModel task interface of the in-hand-rotation-mjlab world model."""

import mujoco
import torch
from in_hand_rotation_mjlab.world_model.model import quat_to_rot6d
from in_hand_rotation_mjlab.world_model.policy import mlp
from in_hand_rotation_mjlab.world_model.record import state_slices
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_conjugate, quat_mul, quat_unique

from .hand import BALL_MASS_KG, BALL_RADIUS_M, LINK_NAMES
from .mdp import rewards as R

MEMORY = (("r", 20), ("r1", 20), ("a1", 20), ("a2", 20), ("ema", 1), ("contact", 5), ("age", 1), ("time", 1),
          ("start", 1), ("end", 1), ("bias", 20))


def _slices(layout):
    out, i = {}, 0
    for name, dim in layout:
        out[name] = slice(i, i + dim)
        i += dim
    return out, i


M, MEM_DIM = _slices(MEMORY)


def quat_to_matrix(q):
    """Return the rotation matrices of wxyz quaternions."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def skew(axis):
    """Return K and K @ K of the Rodrigues formula for a unit axis."""
    K = torch.zeros(3, 3, device=axis.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    return K, K @ K


class HandFK:
    """Link positions in the palm frame from the joint angles."""

    def __init__(self, mj_model, link_names, joint_names, device):
        def body_id(name):
            for key in (name, "robot/" + name):
                i = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, key)
                if i >= 0:
                    return i
            raise KeyError(name)

        def under_palm(b):
            while b > 0:
                if b == self.palm:
                    return True
                b = int(mj_model.body_parentid[b])
            return False

        self.palm = body_id("right_palm_link")
        joint_short = [(mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").split("/")[-1]
                       for j in range(mj_model.njnt)]
        as_tensor = lambda x: torch.tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.chain = []
        for b in sorted(b for b in range(mj_model.nbody) if b != self.palm and under_palm(b)):
            joints = [j for j in range(mj_model.njnt) if mj_model.jnt_bodyid[j] == b]
            if len(joints) != 1 or mj_model.jnt_type[joints[0]] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"body {b} must have exactly one hinge joint")
            j = joints[0]
            K, KK = skew(as_tensor(mj_model.jnt_axis[j]))
            self.chain.append(dict(body=b, parent=int(mj_model.body_parentid[b]), pos=as_tensor(mj_model.body_pos[b]),
                                   rot=quat_to_matrix(as_tensor(mj_model.body_quat[b])), K=K, KK=KK,
                                   q=joint_names.index(joint_short[j])))
        self.eye = torch.eye(3, device=device)
        self.links = [body_id(n) for n in link_names]

    def __call__(self, q):
        """Return the link positions in the palm frame."""
        eye = self.eye.expand(*q.shape[:-1], 3, 3)
        pose = {self.palm: (eye, torch.zeros(*q.shape[:-1], 3, device=q.device))}
        for link in self.chain:
            rot, pos = pose[link["parent"]]
            angle = q[..., link["q"]]
            s, c = torch.sin(angle)[..., None, None], torch.cos(angle)[..., None, None]
            pose[link["body"]] = (rot @ link["rot"] @ (self.eye + s * link["K"] + (1 - c) * link["KK"]),
                                  pos + (rot @ link["pos"].unsqueeze(-1)).squeeze(-1))
        return torch.stack([pose[b][1] for b in self.links], -2)


class CollisionHead(torch.nn.Module):
    """Finger self-collision logits learned from the contact sensor."""

    def __init__(self, n_out, hidden=256):
        super().__init__()
        self.net = mlp(20, (hidden, hidden), n_out, torch.nn.ELU)
        self.register_buffer("mu", torch.zeros(20))
        self.register_buffer("sd", torch.ones(20))

    def forward(self, q):
        return self.net((q - self.mu) / self.sd)


class TennisWorldModelTask:
    """State, memory, rewards and policy input of the tennis task."""
    nj = 20
    d_state = 3 * 20 + 13
    d_ctx = 5
    obs_dim = 89 + 3 * 20

    def __init__(self, env):
        self.env, self.dev = env, env.device
        self.robot, self.ball = env.scene["robot"], env.scene["object"]
        self.action = env.action_manager.get_term("joint_pos")
        self.motion = env.command_manager.get_term("motion")
        self.S = state_slices(self.nj)
        self.dt = float(env.step_dt)

        self.joint_ids = ids = torch.as_tensor(self.action._target_ids).to(self.dev).long()
        self.jq = self.robot.indexing.joint_q_adr.to(self.dev).long()[ids]
        self.jv = self.robot.indexing.joint_v_adr.to(self.dev).long()[ids]
        self.bq = self.ball.indexing.free_joint_q_adr.to(self.dev).long()
        self.bv = self.ball.indexing.free_joint_v_adr.to(self.dev).long()
        self.base_p = self.robot.data.root_link_pos_w.clone()
        self.base_q = self.robot.data.root_link_quat_w.clone()
        to_palm = quat_to_matrix(self.base_q[0]).T
        self.ex, self.ey, self.ez = to_palm.unbind(-1)

        cfg = self.action.cfg
        self.alpha, self.clip = float(cfg.alpha), cfg.residual_clip
        scale = self.action._scale
        self.scale = scale if isinstance(scale, torch.Tensor) else torch.full((self.nj,), float(scale), device=self.dev)
        self.default = self.robot.data.default_joint_pos[0, ids].clone()
        limits = self.robot.data.joint_pos_limits[0, ids]
        self.joint_range = (limits[:, 1] - limits[:, 0]).clamp_min(1e-6)

        frames = self.motion._frames
        self.ref_q, self.ref_links, self.ref_ball = frames["joint_pos"], frames["link_pos"], frames["object_pose"]
        self.ref_axis = self.motion._bounded_object_axis_points.reshape(self.ref_q.shape[0], -1)
        joint_names = [self.robot.joint_names[int(i)] for i in ids.cpu()]
        self.fk = HandFK(env.sim.mj_model, LINK_NAMES, joint_names, self.dev)

        rm = env.reward_manager
        self.names = list(rm._term_names)
        self.weights = {n: float(rm.get_term_cfg(n).weight) for n in self.names}
        self.spin_target = float(rm.get_term_cfg("spin").params["target"])
        self.collision_ids = torch.tensor(R.collision_ids(env.scene["finger_collision"]), device=self.dev)
        self.tip_links = torch.tensor(R.TIP_LINK_IDX, device=self.dev)
        friction = env.sim.model.geom_friction
        friction = (friction[0] if friction.ndim == 3 else friction)[:, 0]
        hand = self.robot.indexing.geom_ids.long()
        self.hand_geoms = hand[friction[hand] > 0]
        self.collision_head: CollisionHead | None = None

    def read_state(self, ids=None):
        i = slice(None) if ids is None else ids
        qpos, qvel = self.env.sim.data.qpos[i], self.env.sim.data.qvel[i]
        base_p, base_q = self.base_p[i], self.base_q[i]
        ball_quat_w = qpos[:, self.bq[3:]]
        quat = quat_unique(quat_mul(quat_conjugate(base_q), ball_quat_w))
        return torch.cat([
            qpos[:, self.jq], qvel[:, self.jv], self.action._targets[i],
            quat_apply_inverse(base_q, qpos[:, self.bq[:3]] - base_p), quat,
            quat_apply_inverse(base_q, qvel[:, self.bv[:3]]),
            quat_apply_inverse(base_q, quat_apply(ball_quat_w, qvel[:, self.bv[3:]])),
        ], -1)

    def read_collisions(self):
        return (self.env.scene["finger_collision"].data.found > 0)[:, self.collision_ids].float()

    def read_memory(self):
        env, rm, n = self.env, self.env.reward_manager, self.env.num_envs
        flat = lambda x: x.float().reshape(n, -1)  # noqa: E731
        return torch.cat([
            flat(self.action._processed_actions), flat(rm.get_term_cfg("smooth").func.r2),
            flat(env.action_manager.action), flat(env.action_manager.prev_action),
            flat(rm.get_term_cfg("steady").func.ema), flat(rm.get_term_cfg("contact").func.ema),
            flat(env.episode_length_buf), flat(self.motion.time_steps), flat(self.motion.trajectory_starts),
            flat(self.motion.trajectory_ends), flat(self.robot.data.encoder_bias[:, self.joint_ids]),
        ], -1)

    def read_context(self):
        n, model = self.env.num_envs, self.env.sim.model
        per_env = lambda x: x if x.ndim >= 2 else x[None].expand(n, *x.shape)  # noqa: E731
        kp, vin = self.env.servo_scale[:, :1], self.env.servo_scale[:, 1:]
        body, geom = int(self.ball.indexing.body_ids[0]), int(self.ball.indexing.geom_ids[0])
        friction = per_env(model.geom_friction)[:, :, 0]
        return torch.cat([kp, vin, per_env(model.body_mass)[:, body].reshape(n, 1) / BALL_MASS_KG,
                          friction[:, geom].reshape(n, 1), friction[:, self.hand_geoms].mean(-1, keepdim=True)],
                         -1).float()

    def frame(self, mem):
        t = mem[..., M["time"]].squeeze(-1)
        start, end = mem[..., M["start"]].squeeze(-1), mem[..., M["end"]].squeeze(-1)
        return (start + torch.minimum(t.clamp_min(0), end - start - 1)).long()

    def motion_obs(self, frame):
        return torch.cat([self.ref_q[frame], self.ref_axis[frame], self.ref_links[frame].flatten(-2)], -1)

    def policy_obs(self, s, mem, noise=False):
        q = s[..., self.S["q"]] - self.default + mem[..., M["bias"]]
        qd = 0.25 * s[..., self.S["qd"]]
        if noise:
            q = q + torch.empty_like(q).uniform_(-0.015, 0.015)
            qd = qd + torch.empty_like(qd).uniform_(-0.05, 0.05)
        return torch.cat([self.motion_obs(self.frame(mem)), q, qd, mem[..., M["a1"]]], -1)

    def residual(self, mem, a):
        r = a.clamp(-1, 1) * self.scale
        if self.clip is not None:
            r = r.clamp(*self.clip)
        return self.alpha * r + (1 - self.alpha) * mem[..., M["r"]]

    def command(self, mem, r_new):
        return self.ref_q[self.frame(mem)] + r_new - mem[..., M["bias"]]

    def rewards(self, s2, mem, a, r_new):
        """Return the weighted reward rates and the updated EMAs."""
        S = self.S
        q, p, v, w = s2[..., S["q"]], s2[..., S["p"]], s2[..., S["v"]], s2[..., S["w"]]
        frame = self.frame(mem)
        links = self.fk(q)
        wz, vz = w @ self.ez, v @ self.ez
        age = mem[..., M["age"]].squeeze(-1) + 1
        t = {}
        t["ball_pos"] = torch.exp(-((p - self.ref_ball[frame][..., :3]).norm(dim=-1) / R.BALL_SIGMA).square())
        t["spin"], t["overspeed"] = R.spin_terms(wz, self.spin_target)
        t["bounce"] = R.bounce_terms(vz)
        t["axis"] = R.axis_terms(w @ self.ex, w @ self.ey)
        warm = (age * self.dt > R.STEADY_WARM_S).float()
        t["steady"], ema = R.steady_terms(wz, mem[..., M["ema"]].squeeze(-1), warm, self.dt, self.spin_target)
        tip_dist = (links[..., self.tip_links, :] - p.unsqueeze(-2)).norm(dim=-1) - BALL_RADIUS_M
        t["contact"], contact = R.contact_terms(tip_dist, mem[..., M["contact"]], self.dt)
        t["link_pos"] = torch.exp(-((links - self.ref_links[frame]).norm(dim=-1) / 0.025).square()).mean(-1)
        t["joint_pos"] = torch.exp(-(((q - self.ref_q[frame]).abs() / self.joint_range) / 0.1).square()).mean(-1)
        a1, a2 = mem[..., M["a1"]], mem[..., M["a2"]]
        t["action_rate"] = ((a - a1).square() + (a - 2 * a1 + a2).square()).sum(-1)
        t["smooth"] = R.smooth_terms(r_new, mem[..., M["r"]], mem[..., M["r1"]]) * (age >= R.SMOOTH_WARM).float()
        if self.collision_head is not None:
            t["finger_collision"] = torch.sigmoid(self.collision_head(q)).sum(-1)
        return {n: self.weights[n] * x for n, x in t.items()}, ema, contact

    def lost_prob(self, s2, mem):
        dist = (s2[..., self.S["p"]] - self.ref_ball[self.frame(mem)][..., :3]).norm(dim=-1)
        return torch.sigmoid((dist - R.LOST_DIST) / 0.002)

    def next_memory(self, mem, a, r_new, ema, contact):
        out = mem.clone()
        out[..., M["r1"]] = mem[..., M["r"]]
        out[..., M["r"]] = r_new
        out[..., M["a2"]] = mem[..., M["a1"]]
        out[..., M["a1"]] = a
        out[..., M["ema"]] = ema.unsqueeze(-1)
        out[..., M["contact"]] = contact
        out[..., M["age"]] += 1
        out[..., M["time"]] += 1
        return out

    def critic_features(self, s, mem, ctx):
        S = self.S
        return torch.cat([s[..., S["q"]], s[..., S["qd"]], s[..., S["p"]], quat_to_rot6d(s[..., S["quat"]]),
                          s[..., S["v"]], s[..., S["w"]], mem[..., M["r"]], mem[..., M["a1"]], mem[..., M["ema"]],
                          mem[..., M["contact"]], self.motion_obs(self.frame(mem)), ctx], -1)
