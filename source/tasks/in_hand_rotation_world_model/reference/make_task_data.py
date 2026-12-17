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

"""Build the task data file (reference, ball target, start states, tip offsets, spin target) from a retargeted clip."""

import argparse
import os
import time
from pathlib import Path

import mujoco
import mujoco.rollout
import numpy as np
from mjlab.entity import EntityCfg

from ..config.ball import ball_radius, ball_spec
from ..config.hand import BASE_POS, FINGERS, JOINT_NAMES, LINK_NAMES, NJ, PALM, PALM_UP, TIP_LINKS, link_index
from ..mdp.rewards import MIN_SPIN

HZ = 50.0
MIN_LOOP_S = 8.0  # s, shortest repeating section of the clip; set for the tennis-ball spin clip
TIP_CONTACT_PERCENTILE = 80  # tip offset: this share of the fingertip-ball contacts is closer
STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS


def find_loop(q, fps):
    """Return the start, end and error of the section whose end poses and velocities match best."""
    v = np.gradient(q, 1.0 / fps, axis=0)
    step = max(1, round(fps / 10))
    best = (np.inf, 0, len(q) - 1)
    for s in range(0, len(q) // 3, step):
        for e in range(s + min(round(MIN_LOOP_S * fps), len(q) // 2), len(q), step):
            err = np.linalg.norm(q[s] - q[e]) + 0.1 * np.linalg.norm(v[s] - v[e])
            if err < best[0]:
                best = (err, s, e)
    return best[1], best[2], best[0]


def unroll(q, a, b, seconds, fps):
    """Return the clip at HZ repeating [a, b) in a whole number of steps, that number and the first repeated step."""
    na, period = round(a * HZ / fps), max(1, round((b - a) * HZ / fps))
    n = np.arange(int(seconds * HZ))
    x = np.where(n < na, n * fps / HZ, a + (n - na) % period * (b - a) / period)
    i = np.floor(x).astype(int)
    w = (x - i)[:, None]
    nxt = np.where(i + 1 >= b, a, np.minimum(i + 1, len(q) - 1))  # the last loop frame blends into the first
    return (1 - w) * q[i] + w * q[nxt], period, na


def link_positions(hand: EntityCfg, q):
    """Return the palm and finger link positions of each frame in the palm frame."""
    m = hand.spec_fn().compile()
    d = mujoco.MjData(m)
    qadr = [m.jnt_qposadr[m.joint(n).id] for n in JOINT_NAMES]
    bodies = [m.body(n).id for n in LINK_NAMES]
    palm = m.body(PALM).id
    out = np.zeros((len(q), len(bodies), 3))
    for t, qt in enumerate(q):
        d.qpos[qadr] = qt
        mujoco.mj_kinematics(m, d)
        out[t] = (d.xpos[bodies] - d.xpos[palm]) @ d.xmat[palm].reshape(3, 3)
    return out


class SettleScene:
    """Palm-up hand with its MJCF position actuators and a free tennis ball."""

    def __init__(self, hand: EntityCfg, ball_xml):
        """Build the scene with the hand base at the task's fixed wrist pose."""
        spec = hand.spec_fn()
        spec.body(PALM).pos, spec.body(PALM).quat = list(BASE_POS), list(PALM_UP)
        spec.worldbody.add_frame().attach_body(ball_spec(Path(ball_xml)).body("ball"), "", "")
        spec.body("ball").pos = [0, 0, 1]
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        self.qadr = [m.jnt_qposadr[m.joint(n).id] for n in JOINT_NAMES]
        self.aid = [m.actuator(n).id for n in JOINT_NAMES]
        self.lo, self.hi = m.jnt_range[[m.joint(n).id for n in JOINT_NAMES]].T
        self.ball_q = m.jnt_qposadr[m.joint("ball_free").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball_free").id]
        self.ball_geom = m.geom("ball").id
        self.radius = ball_radius(m)
        self.palm = m.body(PALM).id
        self.knuckles = [m.body(LINK_NAMES[link_index(f, 1)]).id for f in range(2, FINGERS + 1)]
        self.tips = [m.body(n).id for n in TIP_LINKS]
        self.tip_geoms = [[g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]]
                          for b in self.tips]

    def palm_center(self):
        """Return the point between the palm base and the knuckles."""
        return 0.5 * (self.d.xpos[self.knuckles].mean(0) + self.d.xpos[self.palm])

    def tip_points(self):
        """Return the centres of the fingertip collision geoms."""
        return np.array([self.d.geom_xpos[g].mean(0) for g in self.tip_geoms])

    def place(self, q, ball_pos):
        """Set the hand at rest at q and the ball at rest at ball_pos."""
        d = self.d
        mujoco.mj_resetData(self.m, d)
        d.qpos[self.qadr] = q
        d.ctrl[self.aid] = q
        d.qpos[self.ball_q:self.ball_q + 7] = [*ball_pos, 1, 0, 0, 0]
        mujoco.mj_forward(self.m, d)

    def ball_contacts(self):
        """Return the bodies touching the ball."""
        d, m = self.d, self.m
        return {int(m.geom_bodyid[c.geom2 if c.geom1 == self.ball_geom else c.geom1])
                for c in d.contact[:d.ncon] if self.ball_geom in (c.geom1, c.geom2)}

    def nest_pos(self, q, step=0.002):
        """Return the highest ball position between the thumb and the other fingertips touching the hand."""
        self.place(q, [0, 0, 1])
        tips = self.tip_points()
        xy = 0.5 * (tips[0, :2] + tips[1:, :2].mean(0))
        z, z_low = tips[:, 2].max() + self.radius + 0.01, self.palm_center()[2] + self.radius
        while z > z_low:
            self.place(q, [*xy, z - step])
            if any(self.ball_geom in (c.geom1, c.geom2) and c.dist < 0.001 for c in self.d.contact[:self.d.ncon]):
                break
            z -= step
        return np.array([*xy, z])


def start_states(scene, poses, frames, n, args, rng):
    """Return the settled hand and ball states in which the ball stayed on the fingertips."""
    m, d = scene.m, scene.d
    nstate = mujoco.mj_stateSize(m, STATE)
    nstep = int(round(args.duration / m.opt.timestep))
    check = int(round(args.check_from / m.opt.timestep))
    min_h = scene.radius + 0.015  # 1.5 cm clearance; set for the tennis-ball spin task
    datas = [mujoco.MjData(m) for _ in range(args.threads)]
    out = {k: [] for k in ("q_hand", "ball_pos", "ball_quat", "frame")}
    for c0 in range(0, n, args.chunk):
        nb = min(args.chunk, n - c0)
        k = rng.integers(len(poses), size=nb)
        q0 = np.clip(poses[k] + rng.uniform(-args.noise, args.noise, (nb, NJ)), scene.lo, scene.hi)
        init, palm_z = np.zeros((nb, nstate)), np.zeros(nb)
        for b in range(nb):
            p = scene.nest_pos(q0[b])
            p[:2] += rng.uniform(-args.jitter, args.jitter, 2)
            scene.place(q0[b], p)
            palm_z[b] = scene.palm_center()[2]
            mujoco.mj_getState(m, d, init[b], STATE)
        ctrl = np.zeros((nb, nstep, m.nu))
        ctrl[:, :, scene.aid] = q0[:, None]
        state, _ = mujoco.rollout.rollout(m, datas, init, ctrl)
        height = (state[:, check:, 1 + scene.ball_q + 2] - palm_z[:, None]).min(1)
        for b in range(nb):
            mujoco.mj_setState(m, d, state[b, -1], STATE)
            mujoco.mj_forward(m, d)
            ball = d.qpos[scene.ball_q:scene.ball_q + 3].copy()
            touching = scene.ball_contacts()
            if ((np.linalg.norm(scene.tip_points() - ball, axis=1) < args.tip_dist).all()
                    and sum(t in touching for t in scene.tips) >= args.min_tips and height[b] >= min_h
                    and scene.palm not in touching
                    and np.linalg.norm(d.qvel[scene.ball_v:scene.ball_v + 3]) < args.still_vel):
                out["q_hand"].append(d.qpos[scene.qadr].copy())
                out["ball_pos"].append(ball)
                out["ball_quat"].append(d.qpos[scene.ball_q + 3:scene.ball_q + 7].copy())
                out["frame"].append([frames[k[b]]])
        print(f"{c0 + nb}/{n} tried, {len(out['frame'])} kept", flush=True)
    return {k: np.array(v, dtype=np.int64 if k == "frame" else np.float64).reshape(len(v), -1)
            for k, v in out.items()}


def tip_offsets(scene, states):
    """Return per fingertip the tip-link-origin to ball-surface distance that most of its ball contacts are within."""
    d = scene.d
    dist = [[] for _ in scene.tips]
    for q, pos in zip(states["q_hand"], states["ball_pos"]):
        scene.place(q, pos)
        touching = scene.ball_contacts()
        for i, b in enumerate(scene.tips):
            if b in touching:
                dist[i].append(np.linalg.norm(d.xpos[b] - pos) - scene.radius)
    if not all(dist):
        raise SystemExit("a fingertip never touches the ball in the start states; its contact offset is unknown")
    return np.array([np.percentile(v, TIP_CONTACT_PERCENTILE) for v in dist])


def video_spin(path, min_pts=12):
    """Return the ball angular velocity (N, 3) per frame pair of a video, in camera axes (x right, y down, z into the
    scene). The ball is found as a yellow blob (a tennis ball), features inside it are tracked by optical flow, lifted
    onto the camera-side half of the sphere and the rotation between two frames is fitted (Kabsch)."""
    import cv2  # only needed for a video: pip install opencv-python-headless

    def circle(f):
        m = cv2.morphologyEx(cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), (25, 80, 100), (45, 255, 255)),
                             cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea, default=None)
        if c is None or cv2.contourArea(c) < 500:
            return None
        p = c[:, 0, :].astype(float)  # least-squares circle, since fingers hide part of the outline
        (cx, cy, k), *_ = np.linalg.lstsq(np.c_[2 * p, np.ones(len(p))], (p ** 2).sum(1), rcond=None)
        return np.array([cx, cy]), np.sqrt(k + cx ** 2 + cy ** 2), m

    def lift(pts, c, r):
        uv = (pts - c) / r
        r2 = (uv ** 2).sum(1)
        return np.c_[uv, -np.sqrt(np.clip(1 - r2, 0, None))], r2 < 0.85 ** 2  # the rim has large depth error

    cap, frames = cv2.VideoCapture(str(path)), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while (f := cap.read()[1]) is not None:
        if f.shape[1] > 1280:
            f = cv2.resize(f, (1280, int(f.shape[0] * 1280 / f.shape[1])), interpolation=cv2.INTER_AREA)
        frames.append(f)
    omega, lk = [], dict(winSize=(21, 21), maxLevel=3)
    for f0, f1 in zip(frames, frames[1:]):
        b0, b1 = circle(f0), circle(f1)
        if b0 is None or b1 is None:
            continue
        (c0, r0, m0), (c1, r1, _) = b0, b1
        mask = np.zeros_like(m0)
        cv2.circle(mask, tuple(c0.astype(int)), int(0.8 * r0), 255, -1)
        mask &= m0 | cv2.inRange(cv2.cvtColor(f0, cv2.COLOR_BGR2HSV), (0, 0, 170), (180, 60, 255))  # felt and seam
        g0, g1 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(g0, 200, 0.01, 5, mask=mask)
        if p0 is None or len(p0) < min_pts:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, **lk)
        pb, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, **lk)
        good = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(pb - p0, axis=2)[:, 0] < 1.0)
        (a, ok0), (b, ok1) = lift(p0[good, 0], c0, r0), lift(p1[good, 0], c1, r1)
        ok = ok0 & ok1
        if ok.sum() < min_pts:
            continue
        u, _, vt = np.linalg.svd(a[ok].T @ b[ok])
        rot = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        ang = np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))
        axis = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
        omega.append(axis / (2 * np.sin(ang)) * ang * fps if ang > 1e-6 else np.zeros(3))
    print(f"{path}: ball spin measured on {len(omega)} of {len(frames) - 1} frame pairs")
    return np.array(omega)


def spin_target(path):
    """Return the wanted ball spin about the palm normal [rad/s] from a ball spin measured in a human video.

    path is a top-view video (camera above the palm looking down, so camera z is the palm normal pointing down) or an
    npz with omega (N, 3) already measured from one (video_spin). The speed is that of the mean angular velocity (the
    net spin, back-and-forth rolling cancels); its sign is negative for clockwise seen from above, the spin direction
    of the reward.
    """
    omega = np.load(path)["omega"] if Path(path).suffix == ".npz" else video_spin(path)
    if len(omega) == 0:
        raise SystemExit(f"{path}: no ball spin could be measured")
    mean = omega.mean(0)
    if not np.linalg.norm(mean) >= MIN_SPIN:
        raise SystemExit(f"{path}: the measured net ball spin {np.linalg.norm(mean):.3f} rad/s is below {MIN_SPIN} rad/s")
    if abs(mean[2]) < 0.5 * np.linalg.norm(mean):
        raise SystemExit(f"{path}: the mean spin axis is far from the camera axis; use a top-view video")
    return float(-np.sign(mean[2]) * np.linalg.norm(mean))


def contact_shares(scene, states):
    """Return per fingertip the share of the reference-frame start states in which it touches the ball (printed as a check)."""
    touch = []
    for q, pos, frame in zip(states["q_hand"], states["ball_pos"], states["frame"][:, 0]):
        if frame >= 0:
            scene.place(q, pos)
            touching = scene.ball_contacts()
            touch.append([b in touching for b in scene.tips])
    return np.mean(touch, 0)


def palm_frame_target(ball_pos):
    """Return the median ball position in the palm frame with the ball orientation of the world frame."""
    w, x, y, z = PALM_UP
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    pos = (np.median(ball_pos, 0) - np.array(BASE_POS)) @ rot
    return np.r_[pos, w, -x, -y, -z]


def main(argv=None):
    """Write the task data file of a retargeted clip."""
    from ..config import TASKS

    parser = argparse.ArgumentParser(prog="make_task_data.py", description=__doc__)
    parser.add_argument("qref", help="npz with q (T, 20): finger_r_joint1..20 in rad, and its frame rate fps")
    parser.add_argument("--out", required=True, help="task data npz")
    parser.add_argument("--fps", type=float, default=None, help="frame rate of qref when it stores no fps")
    parser.add_argument("--spin", required=True,
                        help="top-view video of the human hand spinning the ball (or an npz with its omega (N, 3))")
    parser.add_argument("--contact-target", type=float, nargs=5, default=(0.8, 0.5, 0.5, 0.5, 0.0),
                        metavar=("THUMB", "INDEX", "MIDDLE", "RING", "LITTLE"),
                        help="share of time each fingertip should touch the ball, set by its role: 0.8 supports the ball "
                             "from the opposite side, 0.5 rolls it, 0 only touches now and then; set for the tennis-ball spin task")
    parser.add_argument("--task", choices=sorted(TASKS), default=sorted(TASKS)[0], help="hand model of this task")
    parser.add_argument("--seconds", type=float, default=90.0, help="clip length after unrolling the loop")
    parser.add_argument("--n", type=int, default=4000, help="start-state trials on the reference frames")
    parser.add_argument("--n-generic", type=int, default=2000,
                        help="start-state trials on the median pose with joint noise (frame -1)")
    parser.add_argument("--noise", type=float, default=0.1, help="joint noise half-width of generic trials [rad]")
    parser.add_argument("--jitter", type=float, default=0.01, help="horizontal ball start noise half-width [m]; set for the tennis-ball spin task")
    parser.add_argument("--duration", type=float, default=0.5, help="settling time [s]")
    parser.add_argument("--check-from", type=float, default=0.2, help="ball height is checked after this [s]")
    parser.add_argument("--tip-dist", type=float, default=0.08, help="max fingertip to ball centre distance [m]; set for the tennis-ball spin task")
    parser.add_argument("--min-tips", type=int, default=2, help="min fingertips touching the ball")
    parser.add_argument("--still-vel", type=float, default=0.05, help="max final ball speed [m/s]")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    task = TASKS[args.task]
    # Settling uses the original XML position servos, not the training BAM drive.
    hand = task.hand_cfg(actuator="xml")
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    with np.load(args.qref) as f:
        if args.fps is None and "fps" not in f:
            raise SystemExit(f"{args.qref} has no fps; pass --fps")
        q, fps = f["q"].astype(np.float64), float(args.fps or f["fps"])
    a, b, err = find_loop(q, fps)
    q50, period, first = unroll(q, a, b, args.seconds, fps)
    if len(q50) - 2 - period < first:
        raise SystemExit(f"--seconds {args.seconds} is too short to hold one repetition of the loop")
    links = link_positions(hand, q50)
    print(f"{len(q)} frames at {fps:g} Hz, loop {a}-{b} (error {err:.3f}) -> {len(q50)} frames at 50 Hz")

    scene = SettleScene(hand, task.ball_xml)
    ref = start_states(scene, np.clip(q, scene.lo, scene.hi), np.arange(len(q)), args.n, args, rng)
    generic = start_states(scene, np.median(q, 0, keepdims=True), [-1], args.n_generic, args, rng)
    if not len(ref["frame"]):
        raise SystemExit("no reference frame kept the ball; check the clip or loosen the settling checks")
    ball = palm_frame_target(ref["ball_pos"])
    starts = {k: np.concatenate([generic[k], ref[k]]) for k in ref}

    np.savez_compressed(
        args.out, q=q50.astype(np.float32), ball=np.tile(ball, (len(q50), 1)).astype(np.float32),
        links=links.astype(np.float32), dt=np.float64(1.0 / HZ), loop_a=np.int64(len(q50) - 2 - period),
        loop_b=np.int64(len(q50) - 2), fps_in=np.float64(fps),
        tip_offset=tip_offsets(scene, starts), contact_target=np.float64(args.contact_target), spin_target=np.float64(spin_target(args.spin)), **{f"start_{k}": v for k, v in starts.items()})
    print(f"fingertip contact shares of the start states {np.round(contact_shares(scene, starts), 2)} "
          f"(check only; contact target {args.contact_target})")
    print(f"ball target {np.round(ball[:3], 4)} m in the palm frame, start states {len(generic['frame'])} generic + "
          f"{len(ref['frame'])} on reference frames ({time.time() - t0:.0f} s) -> {args.out}")


if __name__ == "__main__":
    main()
