# HX5-D20 hands

Rev.2 and Rev.3 left and right hand configurations. XML and meshes come from the `third_party/robotis_hand` submodule. Each hand keeps its own joint axes and signed ranges, so matching left and right joints can flex in opposite angle directions. A Rev.2 hand runs the Rev.3 [InHandRotationWorldModel](../../../../README.md#inhandrotationworldmodel) policy when launched with the Rev.3 servo settings.

| Hand | Factory |
| --- | --- |
| Rev.2 | `get_hx5_d20_left_rev2_cfg` · `get_hx5_d20_right_rev2_cfg` |
| Rev.3 | `get_hx5_d20_left_rev3_cfg` · `get_hx5_d20_right_rev3_cfg` |

Every factory takes `actuator="bam"` (default) or `actuator="xml"`; see the [actuators README](../../../actuators/README.md).

## Two-hand viewer

Inside the GPU container:

```bash
python scripts/tools/actuators/test_hx5_bam.py
```

One palm-up left/right pair sweeps each matching joint pair in turn (1.2 s per pair) and the overlay shows target and measured angles. Close the window to stop.

| To run | Command |
| --- | --- |
| Original XML position servos | `python scripts/tools/actuators/test_hx5_bam.py --actuator xml` |
| 40 BAM pairs (5 × 8) | `python scripts/tools/actuators/test_hx5_bam.py --num-envs 40 --actuator bam` |
| One headless sweep of 40 pairs | `python scripts/tools/actuators/test_hx5_bam.py --num-envs 40 --headless` |

A headless run prints `PASS` when every joint in every environment has moved at least 2° toward its command.
