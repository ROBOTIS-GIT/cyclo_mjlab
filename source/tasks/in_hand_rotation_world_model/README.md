# InHandRotationWorldModel: HX5 tennis-ball spin with a world-model policy

The HX5-D20 hand, palm up, spins a tennis ball about the vertical axis while following a retargeted human
reference clip. The policy is trained with the world-model learner of
[in-hand-rotation-mjlab](https://github.com/Msornerrrr/in-hand-rotation-mjlab) (SuperMimic style: the actor is
trained by backpropagating imagined returns through a learned differentiable model) on top of the reference-tracking
task frame of [wuji-mjlab](https://github.com/wuji-technology/wuji-mjlab) `pen_spin`.

| Task ID | Hand | Reference |
|---|---|---|
| `Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001` | Rev.3 | ROBOTIS HX5Retargeter |

The joints are driven by the XM335 BAM actuator model (`source/actuators/bam.py`) with the servo settings of the
`model:=hx5_d20_rev3` launch (position mode, P 400). A Rev.2 hand runs the same policy when it is launched with the
Rev.3 settings.

## Setup and usage

Setup and the train / play / export commands are in the
[repository README](../../../README.md#inhandrotationworldmodel). Further options:

- `train.py --check`: compare the world-model rewards with the environment's on the CPU (about 2 minutes).
- `play.py --kp 400,300`: evaluate at several firmware P gains; `--video spin.mp4` records one rollout.
- `export.py --start STATE STEP`: skip the start-state search; `--video-s 0`: no video.

Checkpoints go to `logs/in_hand_rotation_world_model/<task>/<time>/ckpt` every 500 steps.

## Task data

The reference clips and start states are not distributed with the repository (`.gitignore`). A task reads them from
`source/assets/motions/HX5_D20_rev3/tennis_spin`:

```
hx5_retargeter/recipe.json                  wuji pen_spin recipe ({"schema": "wuji_pen_spin_recipe:1", "groups": [...]})
hx5_retargeter/clips/<group>/index.json     wuji clip index (frame_dt 0.02, sha256 of each clip)
hx5_retargeter/clips/<group>/<clip>.npz     reference_qpos (T, 20), wrist_pose_w (T, 7), object_pose_w (T, 7),
                                            link_pos_w (T, 21, 3), 50 Hz
hx5_retargeter/meta.npz                     fps_in, hz, loop_a, loop_b: the repeating section of the clip (export)
start_states/generic_cradle.npz             q_hand (N, 20), ball_pos (N, 3), ball_quat (N, 4, wxyz), frame (N, 1)
start_states/hx5_retargeter.npz             same keys; frame = 30 Hz reference frame, or < 0 for a generic pose
```

Training, evaluation and export stop with the list of missing files when the data is absent; the tests that need it
are skipped.

## Design notes

**Environment.** Kept from wuji-mjlab `pen_spin`: reference playback of the `q_ref` clip, the residual EMA action
(`r' = alpha clip(scale a) + (1 - alpha) r`, target `q_ref + r'`), joint / link tracking rewards, action rate and the
pulse disturbances. Replaced: the pen by a tennis ball (named `cube`, the name pen spin looks up), pen trajectory
tracking by the ball terms of `mdp/rewards.py`, and the reference-object reset by recorded start states. The ball
spins about world z (`SPIN_TARGET` -0.65 rad/s, clockwise seen from above). The policy never sees the ball; the critic
does. The MJCF names are rewritten to the pen-spin convention (`finger_r_link{4(f-1)+j}` -> `right_finger{f}_link{j}`,
palm `right_palm_link`).

**Start states.** Each entry is a state in which the ball stayed in the hand under fixed joint targets. An entry with
`frame >= 0` belongs to that 30 Hz reference frame and the clip starts there; `frame < 0` is a generic support pose.

**Servo model.** Training uses the BAM model of the XM335 at the firmware P gain 400 (`FIRMWARE_KP` in
`hand.py`, `kp_fw` 200 x `kp_scale` 2). Each env draws a P gain scale U(0.6, 1.6) and a supply voltage scale
U(0.85, 1.5) at startup; the world model gets both as context.

**World model** (`world_model.py`). State: q, qd, executed joint target, ball position / quaternion / linear and angular
velocity in the palm frame. Memory: residuals r_t and r_{t-1}, actions a_t and a_{t-1}, steady-spin EMA, contact EMA,
episode age, reference time, clip start and end, encoder bias. Context: servo P gain and voltage scale, ball mass scale,
ball and hand friction. Every reward term is recomputed on predicted states with the helpers of `mdp/rewards.py`;
finger self-collision comes from a head learned on the contact sensor. Time convention: the action of state s_t uses
`q_ref(tau)`, the step reward uses the post-step state with the reference still at tau, and the next state is at
tau + 1.

**Training** (`train.py`, after in-hand-rotation-mjlab `scripts/wm/train_yaw.py`). Each iteration collects one env step
into a GPU replay ring. Every 1 / UTD iterations it fits the world model on k-step open-loop windows plus its
termination head, trains the actor by backpropagating H-step imagined returns through the frozen model with a critic
bootstrap, fits the critic with TD(lambda) on the imagined trajectory, and fits the collision head.

**Deployment file** (`export.py`). Observation (149) = reference command (q_ref 20, ball axis points 6, link positions
63), q - q_default, 0.25 qd, last action. The export picks the start state and clip step that hold and spin closest to
the target, saves the command table, the repeating section the clip wraps into, joint defaults and limits and the
weights, and replays the numpy computation against the simulator step by step.

## Layout

| File | Contents |
|---|---|
| `config/` | task IDs; `hx5_d20_rev3/task_001.py`: hand model, reference clips and start states |
| `hand.py` | HX5 model (link / joint renaming, fingertip sites, BAM actuator starting at P 400), tennis ball |
| `env_cfg.py` | `make_env_cfg(TaskSpec)`: wuji `pen_spin` frame with the ball-spin rewards, events and terminations |
| `mdp/` | spin, steadiness, contact, smoothness and self-collision rewards; start-state reset and ball disturbance |
| `world_model.py` | the task as the world-model learner sees it: state, memory, rewards, termination, policy input |
| `train.py` | data collection, world-model / actor / critic / collision-head updates, `--check` |
| `play.py` | evaluation metrics and video |
| `export.py`, `policy.py` | deployment export, actor loading |

Files derived from wuji-mjlab or in-hand-rotation-mjlab name their source in the license header; see
`THIRD_PARTY_LICENSES.md`.

Trained weights and exported deployment files are not part of this repository.
