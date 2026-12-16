# InHandRotationWorldModel

HX5-D20 Rev.3 spins a tennis ball palm up while following a retargeted human clip. The world-model learner is adapted from [in-hand-rotation-mjlab](https://github.com/Msornerrrr/in-hand-rotation-mjlab); the rewards, task data and servo setup are specific to this task.

| Task ID | Hand | Reference |
|---|---|---|
| `Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001` | Rev.3 | ROBOTIS HX5Retargeter |

Setup and the train / play / export commands are in the [repository README](../../../README.md#inhandrotationworldmodel). Further options:

- `train.py --check`: compare the world-model rewards with the environment's on the CPU.
- `play.py --kp 400,300`: evaluate at several firmware P gains.
- `export.py --out FILE.npz --start STATE STEP`: skip the start-state search; `--video-s 0`: no video.

## Exported policy

Training writes `exported/policy.pt` and `policy.onnx`: float32 `(batch, 143)` observation to `(batch, 20)` action. `params/sim2real.yaml` gives the joint order (`policy_joints`), control period (`step_dt`) and the firmware P gain.

Per control step: `offset = alpha * clip(scale * action) + (1 - alpha) * offset` (zero at reset), joint target = reference joint angles + `offset`. Observation = reference q (20) and link positions in the palm frame (63), q - q_default, qd, last action.

## Task data

`source/assets/motions/HX5_D20_rev3/tennis_spin/tennis_spin.npz`:

```
q (T, 20)            reference joint angles finger_r_joint1..20, one frame per control step
links (T, 21, 3)     palm and finger_r_link1..20 positions in the palm frame
ball (T, 7)          ball target, position + wxyz in the palm frame
dt                   control step [s]
loop_a, loop_b       one exact repetition of the clip; the export wraps from loop_b to loop_a
fps_in               frame rate of the retargeted clip; start_frame counts its frames
tip_offset (5,)      tip link origin to ball surface distance counted as contact, per fingertip
contact_target (5,)  wanted share of time in contact, thumb to little finger
spin_target          ball spin about the palm normal [rad/s], negative is clockwise seen from above
start_q_hand (N, 20), start_ball_pos (N, 3), start_ball_quat (N, 4)
                     settled start states in the env frame
start_frame (N, 1)   clip frame of the state (fps_in), -1 for a generic pose
```

Build it from a retargeted clip (`q` (T, 20) and `fps`) and a top-view video of a human spinning the ball (needs `opencv-python-headless`):

```bash
python -m source.tasks.in_hand_rotation_world_model.reference.make_task_data my_qref.npz --spin my_top_view.mp4 --out my_task.npz
```

The clip's best-matching poses at least 8 s apart give the loop. Start states are reference or generic poses in which a dropped ball settled on the fingertips. The spin target is the net ball spin measured in the video (yellow blob tracking). Point `data` of `config/<hand>/*_task_cfg.py` at the new file.

## Rewards

| Term | Purpose |
|---|---|
| `ball_pos`, `ball_lost` | keep the ball at its target; end the episode 6 cm away |
| `spin`, `overspeed`, `steady` | spin at `spin_target`, not faster, without surges |
| `bounce`, `axis` | no vertical bouncing or sideways rolling |
| `contact` | each fingertip touches the ball for its `contact_target` share |
| `joint_track`, `link_track` | follow the reference clip (DeepMimic [1]) |
| `action_rate`, `action_acc`, `smooth` | smooth actions and offsets |
| `self_touch` | no finger self-collision |

The world model recomputes the same terms on predicted states (`training/world_model.py`), with self-collision from a learned head. Training draws start frames by failure rate (BeyondMimic [2]) and applies servo, friction, mass and palm-tilt randomization. The servo randomization scales the firmware P gain 400 by 0.6–1.6 (P 240–640) and the supply voltage by 0.85–1.5 per environment (`mdp/events.py`), so the policy stays robust around the real hand's P 400; P above 300 is extrapolated by the BAM model.

## Layout

| Path | Contents |
|---|---|
| `config/` | task IDs, task data file, hand and ball entities, env config, sim2real settings |
| `mdp/` | reference playback, offset action, rewards, terminations, events |
| `reference/` | task data builder |
| `training/` | learner, world-model task interface, networks, replay, actor loading |
| `train.py`, `play.py`, `export.py` | training, evaluation, policy and NumPy deployment export |

Files adapted from in-hand-rotation-mjlab keep its notice in the header; its license is `LICENSE.in_hand_rotation_mjlab` (see `THIRD_PARTY_LICENSES.md`).

## References

1. X. B. Peng et al., "DeepMimic," SIGGRAPH 2018. arXiv:1804.02717
2. Q. Liao et al., "BeyondMimic," 2025. arXiv:2508.08241
