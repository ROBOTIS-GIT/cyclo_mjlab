# Actuators

XM335-T323-T BAM model for the HX5-D20 hands.

| File | Contents |
| --- | --- |
| [bam.py](bam.py) | MJLab actuator and per-environment voltage reset |
| [xm335_controller.py](xm335_controller.py) | Firmware gain, voltage slew |
| [params/xm335_m6_fitted_robotis.json](params/xm335_m6_fitted_robotis.json) | Fitted M6 parameters |

## Select an actuator

| Hand factory argument | Drive |
| --- | --- |
| `actuator="bam"` (default) | XM335 M6 model at 12 V and firmware P 200, motor limit about ±1.51 N·m |
| `actuator="xml"` | Original XML position servos, ±0.387 N·m |

Targets are joint positions in radians. A scene with a BAM hand needs the startup event that gives each environment its own friction and damping:

```python
from mjlab.managers.event_manager import EventTermCfg
from source.actuators.bam import prepare_xm335_bam_fields
from source.assets.robots.robotis_hand import get_hx5_d20_left_rev2_cfg, get_hx5_d20_right_rev2_cfg

left = get_hx5_d20_left_rev2_cfg()
right = get_hx5_d20_right_rev2_cfg(actuator="xml")
left.init_state.pos = (0.0, 0.20, 0.0)
right.init_state.pos = (0.0, -0.20, 0.0)
cfg.scene.entities.update(left=left, right=right)
cfg.events["xm335_bam_fields"] = EventTermCfg(func=prepare_xm335_bam_fields, mode="startup")
```

In a standalone simulation, call `sim.expand_model_fields(("dof_frictionloss", "dof_damping"))` after scene initialization instead.

## Firmware P gain

P is the XM335 firmware Position P Gain, not the XML servo `kp`. Hardware identification covered P 50–300, which `XM335BamActuatorCfg.kp_fw` accepts; higher values extrapolate. InHandRotationWorldModel trains at P 400 randomized to 240–640 ([task README](../tasks/in_hand_rotation_world_model/README.md#rewards)). The effective gain is `kp_fw × kp_scale` per environment:

```python
drive, = env.scene["left"].actuators
drive.set_gains(slice(None), kp_scale=torch.full_like(drive.kp_scale, 400 / drive.cfg.kp_fw))
```

## Validate

Runs the same six-second command on CPU MuJoCo and MuJoCo Warp and writes position, voltage and torque to CSV. `--rig-urdf` adds a single-joint bench comparison.

```bash
python scripts/tools/actuators/validate_xm335.py --hand left --output logs/hx5_bam/left_hand.csv
python scripts/tools/actuators/validate_xm335.py --hand right --output logs/hx5_bam/right_hand.csv
```
