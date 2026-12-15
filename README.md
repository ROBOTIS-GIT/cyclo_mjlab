# cyclo_mjlab

[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.11.0-silver.svg)](https://mujoco.readthedocs.io/en/3.11.0/)
[![MJLab](https://img.shields.io/badge/MJLab-1.6.1-silver.svg)](https://github.com/mujocolab/mjlab)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/22.04/)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## Overview

`cyclo_mjlab` is a research-oriented repository built on
[MJLab](https://github.com/mujocolab/mjlab) and
[MuJoCo](https://mujoco.org/). It provides reinforcement learning environments,
task configurations, and motion-processing tools for developing locomotion and
motion-imitation policies for the ROBOTIS K1 humanoid robot.

The repository currently provides:

- **Velocity**: flat-ground velocity-tracking locomotion
- **Mimic (BeyondMimic/PPO)**: Dance1 and Dance2 reference-motion tracking
- Automatic generation of `params/sim2real.yaml` when Velocity or Mimic training starts
- Automatic export of `exported/policy.onnx` and `exported/policy.pt` during Velocity or Mimic play
- **SuperMimic**: differentiable world-model motion tracking with native MuJoCo/mjlab tasks
- **BlinkMimic**: isolated released recipe with a K1 Rev.1 exact-state reference adapter
- [HX5-D20 Rev.2 and Rev.3 hands](#hx5-d20-rev2-and-rev3-hands) with selectable actuators and a two-hand viewer
- [InHandRotationWorldModel](#inhandrotationworldmodel): HX5-D20 Rev.3 tennis-ball spin with a world-model policy on the XM335 BAM model

> [!IMPORTANT]
> This repository currently uses MJLab 1.6.1, MuJoCo 3.11.0, and Python 3.12.

### Locomotion

![Locomotion demo](docs/videos/k1_rl_locomotion_mjlab.webp)

### Motion imitation

![Motion-imitation demo](docs/videos/k1_mimic_dance_mjlab.webp)

### HX5-D20 in-hand tennis-ball rotation

![A palm-up HX5-D20 right hand rotates a tennis ball. The camera arcs around the center hand, pulls back to show 35 hands, then moves in again.](docs/videos/hx5_d20_tennis_spin.webp)

The same trained policy controls each Rev.3 hand from a different initial state. [Train or evaluate the tennis-ball policy](#inhandrotationworldmodel).

## Installation (Docker)

Docker provides a consistent environment with the required Python packages,
MuJoCo libraries, and GPU configuration pre-installed. Conda and a host Python
environment are not required.

### Prerequisites

- Docker Engine with Docker Compose
- NVIDIA GPU with an appropriate NVIDIA driver
- NVIDIA Container Toolkit
- Git and access to this repository

### Steps

1. Clone the repository with its submodules:

   ```bash
   git clone --recurse-submodules git@github.com:ROBOTIS-GIT/cyclo_mjlab.git
   cd cyclo_mjlab
   ```

   If the repository was cloned without submodules, initialize them separately:

   ```bash
   git submodule update --init --recursive
   ```

2. Build the Docker image when needed and start the container:

   ```bash
   ./docker/container.sh start
   ```

3. Enter the running container:

   ```bash
   ./docker/container.sh enter
   ```

After entering the container, the Velocity and Mimic commands below can be
run directly from `/workspace/cyclo_mjlab`.

### Docker commands

| Command | Description |
| --- | --- |
| `./docker/container.sh build` | Build or update the image using the build cache |
| `./docker/container.sh start` | Build if missing, check image compatibility, and start and verify the container |
| `./docker/container.sh recreate` | Check the current image, recreate the container, and verify its runtime and CUDA |
| `./docker/container.sh enter` | Open an interactive shell in the running container |
| `./docker/container.sh stop` | Stop the container |
| `./docker/container.sh logs` | Follow the container logs |
| `./docker/container.sh clean` | Remove the container and image while preserving cache volumes |

The Docker image includes:

- Python 3.12
- MJLab 1.6.1
- MuJoCo and MuJoCo Warp 3.11.0
- Warp 1.14.0
- Runtime dependencies pinned with hashes in `requirements.lock`

The default image/container names are `cyclo-mjlab:latest` and `cyclo_mjlab`.
The Docker image's `version` label identifies its release. Compatibility checks use
the installed runtime versions.

The project source and `logs/` directory are shared with the host, so training
results remain available after the container is removed.

### Upgrading an existing Docker environment

The project requires Python 3.12 and MJLab 1.6.1. Images built for the previous
Python 3.11/MJLab 1.2 environment are incompatible. Updating the checkout does not
update an existing image, even when its tag is `latest`.

After updating the checkout, finish or stop any training or playback before
replacing the container, then run on the host:

```bash
git submodule update --init --recursive
./docker/container.sh build
./docker/container.sh recreate
./docker/container.sh enter
```

`build` updates the image using the build cache; `recreate` replaces the container using that
image. Recreating preserves the source bind mount, training logs, and named cache
volumes, but discards changes stored only in the old container's writable layer.
Keep the same `CYCLO_MJLAB_IMAGE` and `CYCLO_MJLAB_CONTAINER` overrides, if used.

Both `start` and `recreate` check the image against this checkout's
`pyproject.toml` before changing containers. An incompatible image causes the
command to fail with rebuild instructions. After startup, the container's
runtime and CUDA are checked again; failures are reported without declaring the
environment ready. Driver or GPU-access failures require fixing the host's
NVIDIA setup rather than simply rebuilding the image.

To run checks manually inside the container:

```bash
python docker/check_environment.py        # Runtime versions and imports
python docker/check_environment.py --gpu  # Also execute a CUDA tensor operation
```

These checks verify the runtime, not training convergence or individual tasks.

## Try Examples

Both motion-tracking algorithms use `scripts/reinforcement_learning/train.py`
and `play.py`. Task IDs select the algorithm; optional
`--algorithm beyondmimic` or `--algorithm supermimic` makes the choice explicit.

### Velocity

#### Train

```bash
python scripts/reinforcement_learning/train.py Cyclo-Velocity-Flat-K1-Rev1-v0 \
  --env.scene.num-envs 4096
```

#### Play

```bash
python scripts/reinforcement_learning/play.py Cyclo-Velocity-Flat-K1-Rev1-v0 \
  --checkpoint-file logs/rsl_rl/k1_velocity/<run>/model_<iteration>.pt \
  --num-envs 1
```

### Mimic

These commands use BeyondMimic/PPO. Tasks are registered directly as
`Cyclo-BeyondMimic-K1-Rev1-Dance1` and `Dance2`.

#### Train Dance1

```bash
python scripts/reinforcement_learning/train.py Cyclo-BeyondMimic-K1-Rev1-Dance1 \
  --env.scene.num-envs 4096
```

#### Train Dance2

```bash
python scripts/reinforcement_learning/train.py Cyclo-BeyondMimic-K1-Rev1-Dance2 \
  --env.scene.num-envs 4096
```

#### Play Dance1

```bash
python scripts/reinforcement_learning/play.py Cyclo-BeyondMimic-K1-Rev1-Dance1 \
  --checkpoint-file logs/rsl_rl/k1_mimic/<run>/model_<iteration>.pt \
  --num-envs 1
```

To display the reference trajectory next to the trained policy during playback:

```bash
python scripts/reinforcement_learning/play.py Cyclo-BeyondMimic-K1-Rev1-Dance1 \
  --checkpoint-file logs/rsl_rl/k1_mimic/<run>/model_<iteration>.pt \
  --num-envs 1 \
  --reference-ghost-offset 1.4,0,0
```

#### Play Dance2

```bash
python scripts/reinforcement_learning/play.py Cyclo-BeyondMimic-K1-Rev1-Dance2 \
  --checkpoint-file logs/rsl_rl/k1_mimic/<run>/model_<iteration>.pt \
  --num-envs 1
```

Replace `<run>` and `<iteration>` with the timestamped run directory and model
iteration to use.

### SuperMimic

Both algorithms use the same Python 3.12 / MJLab 1.6.1 environment. Initialize
the SuperMimic source with `git submodule update --init --recursive third_party/supermimic`.
Use the same supported 50 Hz K1 reference NPZ; the internal adapter preserves
the original file:

```bash
WANDB_MODE=offline python \
  scripts/reinforcement_learning/train.py --algorithm supermimic \
  Cyclo-SuperMimic-GenCoord-K1-Rev1-001 \
  --motion-file source/assets/motions/K1_rev1/dance1/dance1.npz --num-envs 64

python scripts/reinforcement_learning/play.py \
  --algorithm supermimic Cyclo-SuperMimic-GenCoord-K1-Rev1-001 \
  --motion-file source/assets/motions/K1_rev1/dance1/dance1.npz \
  --checkpoint-dir logs/supermimic/Cyclo-SuperMimic-GenCoord-K1-Rev1-001/<timestamp> --viewer viser
```

Replace `<timestamp>` with the training run directory. Select
`Cyclo-SuperMimic-MaxCoord-K1-Rev1-001` for maximal-coordinate tracking. Local inference
bundles use `--checkpoint-dir` without requiring W&B sync; they are not PPO
checkpoint files.

### InHandRotationWorldModel

The HX5-D20 Rev.3 right hand, palm up, spins a tennis ball while following a retargeted human reference. The policy is trained with a world-model learner adapted from in-hand-rotation-mjlab, with the joints driven by the XM335 BAM model at the firmware P gain 400 (`model:=hx5_d20_rev3` launch). It needs all submodules (`git submodule update --init --recursive`), since the task registry also loads the K1 and SuperMimic tasks. The reference motion, ball target and start states are one file in the repository (`source/assets/motions/HX5_D20_rev3/tennis_spin/tennis_spin.npz`); to build one from your own retargeted recording, see the [task README](source/tasks/in_hand_rotation_world_model/README.md#task-data).

Preview the retargeted right-hand joint motion at the recorded rate in MuJoCo:

```bash
python scripts/tools/motion/replay_hand_npz.py -f source/assets/motions/HX5_D20_rev3/tennis_spin/tennis_spin.npz --loop
```

```bash
python scripts/reinforcement_learning/train.py Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001 --envs 1024 --iters 4000

python scripts/reinforcement_learning/play.py Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001 \
  logs/in_hand_rotation_world_model/Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001/<timestamp>/ckpt/actor_4000.pt

# Regenerate the TorchScript and ONNX policies for this run.
python scripts/reinforcement_learning/export.py --algorithm in_hand_rotation_world_model Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001 \
  logs/in_hand_rotation_world_model/Cyclo-InHandRotationWorldModel-TennisSpin-HX5-Rev3-001/<timestamp>/ckpt/actor_4000.pt
```

At the end of training the run contains `exported/policy.pt` (TorchScript), `exported/policy.onnx` and `params/sim2real.yaml`. The YAML records the training arguments, joint order, control period, reference file and filtered action settings. Both policies take 143 observations and return 20 normalized actions. The observation normalizer is included. For the NumPy-based hand deployment node, append `--out hx5_tennis.npz` to the export command.

`play.py` prints the held share, spin, reference error and self-collision metrics (`--video spin.mp4` records a rollout). `export.py --out FILE.npz` writes the NumPy deployment file of the real-hand node and replays its computation against the simulator. 1024 environments for 4000 iterations take about 45 minutes on an L4. Task design, options and file layout: [task README](source/tasks/in_hand_rotation_world_model/README.md).

## HX5-D20 Rev.2 and Rev.3 hands

Both revisions have left and right hand factories that load their XML and meshes from the `third_party/robotis_hand` submodule. All four assets support the same hardware-fitted XM335-T323-T BAM model across all 20 joints per hand. Each hand uses its own joint axes and signed ranges, so corresponding left and right joints can flex in opposite angle directions. The hand assets and viewer can be used directly. A Rev.2 hand runs the [InHandRotationWorldModel](#inhandrotationworldmodel) Rev.3 policy when it is launched with the Rev.3 servo settings.

### Run the two-hand viewer

Inside the GPU container, run the following command to open one pair with BAM. MJLab runs the physics on MuJoCo Warp, and the native MuJoCo viewer displays the hands.

```bash
cd /workspace/cyclo_mjlab
python scripts/tools/actuators/test_hx5_bam.py
```

The palms face up above a blue-gray checkered floor. The wrist bases sit at world Z = 4 cm, with the visual floor at Z = −5.5 cm. The viewer moves one matching left/right joint pair at a time through 20 pairs. Each movement takes 1.2 simulated seconds. The overlay shows the active joint names and the target and measured angles in degrees for the first hand pair. Close the window to stop the repeating sweep.

| To run | Command inside the container |
| --- | --- |
| One pair with the original XML position servos | `python scripts/tools/actuators/test_hx5_bam.py --actuator xml` |
| 40 BAM pairs in one window (5 columns × 8 rows) | `python scripts/tools/actuators/test_hx5_bam.py --num-envs 40 --actuator bam` |
| One full sweep across 40 pairs without opening a window | `python scripts/tools/actuators/test_hx5_bam.py --num-envs 40 --headless` |

Each environment contains one independently simulated left/right pair, so 40 environments means 80 hands and 1,600 driven joints. The viewer applies the selected actuator to both hands. A headless run prints `PASS` and exits when every joint in every environment has moved at least 2° toward its command.

### Select actuators in a task

All four hand factories accept position targets in radians. Choose the actuator for each hand when building the scene.

| Factory argument | Drive model |
| --- | --- |
| `actuator="bam"` (factory and viewer default) | Identified XM335 M6 model at 12 V and firmware P=200, with the fitted voltage slew and zero added command delay. The in-memory model removes the additional XML joint clamp and uses the BAM motor limit of about ±1.51 N·m (±12 × kt / R). |
| `actuator="xml"` | Original XML position servos with the ±0.387 N·m joint torque limit. |

For example, in an MJLab task configuration `cfg`, select BAM for the left hand and XML for the right. Register the startup event once if either hand uses BAM so that each environment gets its own friction and damping fields.

```python
from mjlab.managers.event_manager import EventTermCfg
from source.actuators.bam import prepare_xm335_bam_fields
from source.assets.robots.robotis_hand import (
    get_hx5_d20_left_rev2_cfg,
    get_hx5_d20_right_rev2_cfg,
)

left = get_hx5_d20_left_rev2_cfg()  # BAM is the default for Rev.2 and Rev.3.
right = get_hx5_d20_right_rev2_cfg(actuator="xml")
left.init_state.pos = (0.0, 0.20, 0.0)
right.init_state.pos = (0.0, -0.20, 0.0)
cfg.scene.entities.update(left=left, right=right)
cfg.events["xm335_bam_fields"] = EventTermCfg(func=prepare_xm335_bam_fields, mode="startup")
```

For a standalone MJLab simulation, call `sim.expand_model_fields(("dof_frictionloss", "dof_damping"))` after scene initialization and before stepping with BAM. The viewer and validation use a 5 ms physics step and update actuator controls every step.

### Set the XM335 firmware Position P Gain

With BAM, you can use **P = 50–400 in simulation**, including when training a policy. P is the XM335 firmware **Position P Gain**. It scales the PWM duty cycle commanded for a joint angle error. The XML servo's `kp` is a separate quantity expressed in N·m/rad.

At 12 V, the default is **P = 200**. Hardware identification covered **P = 50–300**, which is also the range accepted by `XM335BamActuatorCfg.kp_fw` at construction. To explore **300 < P ≤ 400**, use runtime gain scaling. Predictions in this interval extrapolate beyond the measured range.

After initializing the environment and before stepping, set the gain on each BAM hand you want to change. This example uses the left hand from the task configuration above.

```python
import torch

drive, = env.scene["left"].actuators
target_p = 400
scale = torch.full_like(drive.kp_scale, target_p / drive.cfg.kp_fw)
drive.set_gains(slice(None), kp_scale=scale)
```

The effective P is `kp_fw × kp_scale`. With the default base of 200, scales of 0.25, 1.0, 1.5 and 2.0 give P values of 50, 200, 300 and 400. Each environment can use its own scale, shared by all 20 joints of that hand. These settings apply to the simulated actuator.

### Validate the XM335 model on either hand

Inside the GPU container, run the same six-second position command on CPU MuJoCo and batched MuJoCo Warp. This drives the first joint and holds the other 19 targets at zero. The CSV includes position, voltage, requested motor torque, and applied joint torque. For a single-joint bench comparison, pass `--rig-urdf` with the path to the XM335 loaded-arm URDF inside the container.

```bash
python scripts/tools/actuators/validate_xm335.py --hand left --output logs/hx5_bam/left_hand.csv
python scripts/tools/actuators/validate_xm335.py --hand right --output logs/hx5_bam/right_hand.csv
```

The validation also checks independent voltage history and partial resets. It reports the pinned BAM CPU/GPU M6 quadratic-friction difference on a 75-point grid. The CSV compares simulators under a synthetic command.

| Implementation | Source |
| --- | --- |
| Rev.2 hand joint mappings and actuator selection | [Left hand](source/assets/robots/robotis_hand/hx5_d20_left_rev2.py) · [Right hand](source/assets/robots/robotis_hand/hx5_d20_right_rev2.py) |
| Rev.3 hand joint mappings and actuator selection | [Left hand](source/assets/robots/robotis_hand/hx5_d20_left_rev3.py) · [Right hand](source/assets/robots/robotis_hand/hx5_d20_right_rev3.py) |
| BAM integration and per-environment voltage reset | [MJLab actuator](source/actuators/bam.py) |
| Firmware gain, voltage slew and fitted M6 parameters | [XM335 controller](source/actuators/xm335_controller.py) · [Parameter file](source/actuators/params/xm335_m6_fitted_robotis.json) |

## Motion Utilities

The motion tools convert K1 CSV motion data into the MuJoCo-ordered NPZ format
and validate or replay the converted trajectory:

```bash
python scripts/tools/motion/csv_to_npz.py --help
python scripts/tools/motion/replay_npz.py --help
python scripts/tools/motion/replay_hand_npz.py --help  # HX5-D20 Rev.3 right-hand reference
```

## License

Software in this repository is distributed under the
[Apache License 2.0](LICENSE), subject to the component notices below. Asset,
reference-data and external-weight rights are described separately in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

### Third-party components

- **MJLab**: Apache License 2.0; see
  [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **HybridRobotics/whole_body_tracking**: MIT License; see
  [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **ROBOTIS AI Sapiens K1 Rev.1 assets**: Apache License 2.0; see
  [LICENSE.ai_sapiens](source/assets/robots/ai_sapiens/LICENSE.ai_sapiens)
- **HybridRobotics/SuperMimic**: Apache License 2.0 with BSD-3-Clause math notices;
  original license, acknowledgements and modification record in
  [third_party/supermimic/PATCHES.md](third_party/supermimic/PATCHES.md)
- **Msornerrrr/in-hand-rotation-mjlab**: Apache License 2.0, retained at [LICENSE.in_hand_rotation_mjlab](source/tasks/in_hand_rotation_world_model/LICENSE.in_hand_rotation_mjlab); adapted files are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **fuyichen0725/blinkmimic**: [MIT](third_party/blinkmimic/LICENSE), with original
  [InstantTrack / supermimic_vibed notices](third_party/blinkmimic/THIRD_PARTY_NOTICES.md).
