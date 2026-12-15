# InHandRotationWorldModel: HX5 tennis-ball spin with a world-model policy

The HX5-D20 hand, palm up, spins a tennis ball about the vertical axis while following a retargeted human reference clip. The policy is trained with a world-model learner adapted from [in-hand-rotation-mjlab](https://github.com/Msornerrrr/in-hand-rotation-mjlab). The policy outputs a filtered joint offset on top of the reference motion.

| Task ID | Hand | Reference |
|---|---|---|
| `Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001` | Rev.3 | ROBOTIS HX5Retargeter |

The joints are driven by the XM335 BAM actuator model (`source/actuators/bam.py`) with the servo settings of the `model:=hx5_d20_rev3` launch (position mode, P 400). A Rev.2 hand runs the same policy when it is launched with the Rev.3 settings.

The task constructs the hand through `get_hx5_d20_right_rev3_cfg()` in [`source/assets/robots/robotis_hand`](../../assets/robots/robotis_hand/hx5_d20_right_rev3.py). BAM is the asset default. The task adds its palm-up pose, 0.95 soft joint-limit factor and P=400 initialization while retaining the asset's fitted drive settings. Data preparation explicitly requests `actuator="xml"` from the same factory for the settling simulation. The XML path in `TaskSpec` is deployment metadata.

## Setup and usage

Setup and the train / play / export commands are in the [repository README](../../../README.md#inhandrotationworldmodel). Further options:

- `train.py --check`: compare the world-model rewards with the environment's on the CPU (about 2 minutes).
- `play.py --kp 400,300`: evaluate at several firmware P gains; `--video spin.mp4` records one rollout.
- For the NumPy export (`--out FILE.npz`), `export.py --start STATE STEP`: skip the start-state search; `--video-s 0`: no video.

Checkpoints go to `logs/in_hand_rotation_world_model/<task>/<time>/ckpt` every 500 steps.

Training writes the resolved arguments under `training_args` in `params/sim2real.yaml`. It saves the final actor as `exported/policy.pt` (TorchScript) and `exported/policy.onnx`. Both accept a float32 `(batch, 143)` observation and return a `(batch, 20)` action. Read the joint order from `policy_joints` and the control period in seconds from `step_dt`. `joint_properties` lists each joint's default position, default velocity and MJCF position limits. The XM335 uses firmware position control, so the torque PD fields `stiffness` and `damping` are null. The firmware Position P Gain and nominal supply voltage are under `hx5.actuator`.

At each control step, clip the policy output to `actions.joint_pos.clip` and multiply by its per-joint `scale`. Apply `hx5.action_filter` to this residual, starting from zero at reset. Then add the current reference joint angles from the NPZ (`actions.joint_pos.offset` is `reference_joint_pos`) to obtain the joint targets in radians. To regenerate these files from a previous run, pass its `ckpt/actor_final.pt` to the export CLI. The command reads the run's `args.json`.

## Task data

The task data is one file in the repository, `source/assets/motions/HX5_D20_rev3/tennis_spin/tennis_spin.npz`:

```
q (T, 20)                joint angles finger_r_joint1..20 of the reference, one frame per control step (dt 0.02)
links (T, 21, 3)         palm and finger_r_link1..20 positions in the palm frame
ball (T, 7)              ball target, position + wxyz in the palm frame (constant: the glove records no ball)
dt                       frame time, which is also the policy step
loop_a, loop_b           control steps of one exact repetition of the looped section; the export wraps from loop_b to loop_a
fps_in                   frame rate of the retargeted clip (the qref npz's fps); start_frame counts its frames
tip_offset (5,)          per fingertip, tip link origin to ball surface distance within which 80% of its ball
                         contacts in the start states lie; the contact reward counts a fingertip as touching below it
contact_target (5,)      per fingertip, share of time it should touch the ball (thumb to little finger, set by its role);
                         the contact reward asks for at least this share of time in contact
spin_target              wanted ball spin about the palm normal [rad/s], negative is clockwise seen from above
start_q_hand (N, 20)     start states: settled joint angles,
start_ball_pos (N, 3)    ball position and wxyz in the env frame (hand base at hand.FIXED_WRIST_POSE_W),
start_ball_quat (N, 4)
start_frame (N, 1)       retargeted-clip frame of the state (fps_in), or -1 for a generic pose
```

Training, evaluation and export stop with an error when the file is missing.

### Building task data from your own recording

`make_task_data.py` turns a retargeted clip (`q` (T, 20) in rad, finger_r_joint1..20 of the right hand, and its `fps`, e.g. the output of the ROBOTIS hand retargeting in cyclo_control) into this file:

```bash
python -m source.tasks.in_hand_rotation_world_model.make_task_data my_qref.npz --spin my_top_view.mp4 --out my_task.npz
```

Reading the video needs OpenCV (`pip install opencv-python-headless`), which the task itself does not use.

1. Reference: the most similar pair of poses (and velocities) at least 8 s apart bounds the repeating section; the clip is unrolled to `--seconds` (90), resampled to 50 Hz, and the link positions come from forward kinematics of the task's hand model.
2. Start states, after HORA [1]: the hand is held at a reference frame (`--n` trials) or at the median pose with joint noise (`--n-generic` trials, frame -1), the ball is lowered between the thumb and the other fingertips and the scene runs 0.5 s with fixed joint targets. A state is kept when every fingertip is within 8 cm of the ball, at least two fingertips touch it, it stays 1.5 cm above its radius over the palm, the palm does not touch it and it has stopped (< 5 cm/s).
3. Ball target: the median settled ball position of the reference-frame start states, in the palm frame.
4. Tip offsets: for each fingertip, the 80th percentile of its tip-link-to-ball-surface distance over the start states in which it touches the ball, so the contact reward follows the hand model's fingertip shape.
5. Contact target: `--contact-target`, one value per fingertip from thumb to little finger, set by the finger's role: 0.8 supports the ball from the opposite side, 0.5 rolls it, 0 only touches now and then (a nonzero target pulls such a finger toward the ball and makes it shake). The default (0.8, 0.5, 0.5, 0.5, 0) is the tennis-ball spin. It is not taken from the reference: in the settled start states the ball rests on the middle and ring fingers and the index finger rarely touches it, and that share as the target trains a policy that leaves the index finger off the ball. The shares are printed as a check.
6. Spin target: from `--spin`, a video of the human hand spinning the ball, filmed from above the palm. The ball is found as a yellow blob (a tennis ball; change the colour range in `video_spin` for other balls), features on it are tracked between frames and the rotation is fitted on the camera-side half of the sphere, giving its angular velocity in camera axes (x right, y down, z into the scene). The target is the speed of the mean angular velocity, so back-and-forth rolling cancels, with the sign of its vertical part. An npz with `omega` (N, 3) measured before is also accepted.

Point `data` of the task's `config/<hand>/task_*.py` at the new file. On the clip of `tennis_spin.npz` (`--n 4000 --n-generic 2000`, the defaults) this takes about a minute on the CPU.

## Design notes

**Environment.** `mdp/reference.py` plays the retargeted clip one frame per control step. `mdp/actions.py` adds a first-order filtered offset to it: `r' = alpha scale a + (1 - alpha) r` with `a` in [-1, 1] and `alpha` the smoothing factor of a 5 Hz low-pass at 50 Hz, joint target `q_ref + r'`, a residual on the reference as in HORA [1] and ManipTrans [2]. Rewards (`mdp/rewards.py`): ball position, spin about world z (`spin_target` of the task data, -0.64 rad/s clockwise seen from above), overspeed, bounce, sideways rolling, steady spin, fingertip contact, joint and link tracking of the reference with Gaussian kernels as in DeepMimic [3], mjlab's `action_rate_l2` and `action_acc_l2`, second difference of the offset and finger self-collision. Episodes start from recorded start states; during training a constant sideways pull on the ball stands in for a palm tilted by up to 5 degrees. The policy never sees the ball; the world-model critic does. Names are those of the HX5 MJCF (`finger_r_joint1..20`, `finger_r_link1..20`, palm `hx5_d20_right_base`).

**Start-frame sampling.** Episodes that start from a generic pose draw their clip frame from 1 s windows weighted by how often episodes starting in each window failed (Laplace-smoothed failure rate with slow forgetting), mixed with 10 % uniform, following the adaptive sampling of BeyondMimic [4].

**Start states.** Each entry is a state in which the ball stayed in the hand under fixed joint targets. An entry with `frame >= 0` belongs to that retargeted-clip frame (`fps_in`) and the clip starts there; `frame < 0` is a generic support pose. Episodes draw one of them uniformly.

**Servo model.** Training uses the BAM model of the XM335 at the firmware P gain 400 (`FIRMWARE_KP` in `hand.py`, `kp_fw` 200 x `kp_scale` 2). Each env draws a P gain scale U(0.6, 1.6) and a supply voltage scale U(0.85, 1.5) at startup; the world model gets both as context.

**World model** (`world_model.py`). State: q, qd, executed joint target, ball position / quaternion / linear and angular velocity in the palm frame. Memory: residuals r_t and r_{t-1}, actions a_t and a_{t-1}, steady-spin EMA, contact EMA, episode age, reference time, clip start and end, encoder bias. Context: servo P gain and voltage scale, ball mass scale, ball and hand friction. Every reward term is recomputed on predicted states with the helpers of `mdp/rewards.py`; finger self-collision comes from a head learned on the contact sensor. Time convention: the action of state s_t uses `q_ref(tau)`, the step reward uses the post-step state with the reference still at tau, and the next state is at tau + 1.

**Training** (`train.py`, after in-hand-rotation-mjlab `scripts/wm/train_yaw.py`). Each iteration collects one env step into a GPU replay ring. Every 1 / UTD iterations it fits the world model on k-step open-loop windows plus its termination head, trains the actor by backpropagating H-step imagined returns through the frozen model with a critic bootstrap, fits the critic with TD(lambda) on the imagined trajectory, and fits the collision head.

**Deployment file** (`export.py`). Observation (143) = reference command (q_ref 20, link positions 63 in the palm frame), q - q_default, qd, last action. The export picks the start state and clip step that hold and spin closest to the target, saves the command table, the repeating section the clip wraps into, joint defaults and limits and the weights, and replays the numpy computation against the simulator step by step.

## Layout

| File | Contents |
|---|---|
| `config/` | task IDs; `hx5_d20_rev3/task_001.py`: shared hand factory, model provenance and task data file |
| `make_task_data.py` | task data file from a retargeted clip |
| `hand.py` | task overrides for the shared HX5 asset (palm up, BAM starting at P 400), tennis ball |
| `env_cfg.py` | `make_env_cfg(TaskSpec)`: scene, observation, action, rewards, events and terminations |
| `mdp/` | reference playback, offset action, rewards and terminations, start-state reset, palm tilt |
| `world_model.py` | the task as the world-model learner sees it: state, memory, rewards, termination, policy input |
| `networks.py` | world model, state error, actor and critic networks |
| `replay.py` | GPU replay ring of collected steps |
| `LICENSE.in_hand_rotation_mjlab` | Apache-2.0 license of the adapted in-hand-rotation-mjlab code |
| `train.py` | data collection, world-model / actor / critic / collision-head updates, `--check` |
| `play.py` | evaluation metrics and video |
| `export.py`, `policy.py` | deployment export, actor loading |

Files adapted from in-hand-rotation-mjlab name their source in the license header; its license is retained at `LICENSE.in_hand_rotation_mjlab`. See `THIRD_PARTY_LICENSES.md`.

Trained weights and exported deployment files are not part of this repository.

## References

1. H. Qi et al., "In-Hand Object Rotation via Rapid Motor Adaptation," CoRL 2022. arXiv:2210.04887
2. K. Li et al., "ManipTrans: Efficient Dexterous Bimanual Manipulation Transfer via Residual Learning," CVPR 2025.
3. X. B. Peng et al., "DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills," SIGGRAPH 2018. arXiv:1804.02717
4. Q. Liao et al., "BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion," 2025. arXiv:2508.08241
