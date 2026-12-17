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

"""Validate and replay an HX5-D20 Rev.3 right-hand reference NPZ in MuJoCo."""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
from source.assets.robots.robotis_hand.hx5_d20_right_rev3 import HX5_D20_RIGHT_REV3_XML_PATH  # noqa: E402
from source.tasks.in_hand_rotation_world_model.config.hand import (  # noqa: E402
    JOINT_NAMES,
    LINK_NAMES,
    PALM,
    PALM_UP,
)

REQUIRED_NPZ_KEYS = ("q", "dt", "links")


def load_npz(path: str | Path) -> dict[str, np.ndarray]:
    motion_path = Path(path).expanduser().resolve()
    if not motion_path.is_file():
        raise FileNotFoundError(f"Motion NPZ was not found: {motion_path}")
    with np.load(motion_path, allow_pickle=False) as data:
        missing = [key for key in REQUIRED_NPZ_KEYS if key not in data]
        if missing:
            raise ValueError(f"Motion NPZ is missing required keys: {missing}")
        output = {key: data[key] for key in REQUIRED_NPZ_KEYS}
    if not all(np.all(np.isfinite(output[key])) for key in REQUIRED_NPZ_KEYS):
        raise ValueError("Motion NPZ contains NaN or infinite values.")
    q, dt, links = output["q"], output["dt"], output["links"]
    if q.ndim != 2 or q.shape[1] != len(JOINT_NAMES) or links.shape != (len(q), len(LINK_NAMES), 3):
        raise ValueError(
            f"HX5 reference requires q (T, {len(JOINT_NAMES)}) and palm-frame links (T, {len(LINK_NAMES)}, 3)."
        )
    if dt.size != 1 or dt.item() <= 0:
        raise ValueError("HX5 dt must be a positive scalar in seconds.")
    return output


def load_model(model_path: Path | None) -> mujoco.MjModel:
    if model_path is None:
        model_path = HX5_D20_RIGHT_REV3_XML_PATH
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"HX5 MJCF was not found: {path}. Check the robotis_hand submodule.")
    spec = mujoco.MjSpec.from_file(str(path))
    # Same fixed, palm-up wrist orientation as the tennis-spin task.
    palm_body = spec.body(PALM)
    if palm_body is None:
        raise ValueError(f"HX5 model must contain the palm body {PALM!r}.")
    palm_body.quat = PALM_UP
    return spec.compile()


def validate_links(model, qpos, links, tolerance):
    palm = model.body(PALM).id
    bodies = [model.body(name).id for name in LINK_NAMES]
    data = mujoco.MjData(model)
    max_error = 0.0
    for pose, target in zip(qpos, links, strict=True):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        actual = (data.xpos[bodies] - data.xpos[palm]) @ data.xmat[palm].reshape(3, 3)
        max_error = max(max_error, np.linalg.norm(actual - target, axis=1).max())
    if max_error > tolerance:
        raise ValueError(f"HX5 palm-frame link error {max_error:.3e} m exceeds tolerance.")
    return max_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_file", "-f", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="HX5-D20 Rev.3 right-hand MJCF path.")
    parser.add_argument("--fps", type=float, help="Replay FPS. Defaults to 1/dt of the NPZ.")
    parser.add_argument(
        "--frame_range",
        nargs=2,
        type=int,
        metavar=("START", "END"),
        help="1-based inclusive replay frame range.",
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--max-frames", type=int, help="Stop after this many displayed frames.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Run schema and forward-kinematics checks without opening a GUI.",
    )
    parser.add_argument(
        "--position-tolerance",
        type=float,
        default=1.0e-5,
        help="Maximum accepted palm-frame link position error in meters.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.speed <= 0.0:
        raise ValueError("--speed must be positive.")

    motion_data = load_npz(args.input_file)
    q = motion_data["q"]
    frames = len(q)
    if frames == 0:
        raise ValueError("Motion contains no frames.")

    start = 0
    end = frames
    if args.frame_range is not None:
        start_arg, end_arg = args.frame_range
        if start_arg < 1 or end_arg < start_arg or end_arg > frames:
            raise ValueError(f"Invalid frame range {args.frame_range}; motion has {frames} frames.")
        start = start_arg - 1
        end = end_arg

    model = load_model(args.model)
    joints = [model.joint(name).id for name in JOINT_NAMES]
    qpos = np.tile(model.qpos0, (frames, 1))
    qpos[:, model.jnt_qposadr[joints]] = q
    max_error = validate_links(model, qpos[start:end], motion_data["links"][start:end], args.position_tolerance)
    print(f"[INFO] HX5 right hand: {frames} frames, {len(joints)} joints, max link error {max_error:.3e} m")
    if args.validate_only:
        print("[INFO] NPZ validation complete.")
        return

    from mujoco import viewer as mj_viewer

    fps = args.fps if args.fps is not None else 1.0 / motion_data["dt"].item()
    if fps <= 0.0:
        raise ValueError("Replay FPS must be positive.")

    palm = model.body(PALM).id
    data = mujoco.MjData(model)
    frame = start
    rendered_frames = 0
    frame_period = 1.0 / (fps * args.speed)
    with mj_viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 0.38
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -35.0
        while viewer.is_running():
            frame_start = time.perf_counter()
            data.qpos[:] = qpos[frame]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)
            viewer.cam.lookat[:] = data.xpos[palm]
            viewer.sync()

            rendered_frames += 1
            if args.max_frames is not None and rendered_frames >= args.max_frames:
                break
            frame += 1
            if frame >= end:
                if not args.loop:
                    break
                frame = start

            delay = frame_period - (time.perf_counter() - frame_start)
            if delay > 0.0:
                time.sleep(delay)
    print("[INFO] NPZ replay complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[ERROR] NPZ replay failed: {error}", file=sys.stderr, flush=True)
        traceback.print_exc()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
