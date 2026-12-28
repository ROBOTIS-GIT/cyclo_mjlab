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
# Author: Eunsung Kim

"""Training, evaluation and playback process; BlinkMimic's MJLab patches stay inside it."""

# The training budget counts from here: the heavy imports are part of it.
import time

PROCESS_START = time.monotonic()

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

from .config import TASKS  # noqa: E402


def train(args, extra, robot, sim_class):
    import yaml
    from blinkmimic.env import DECIMATION, make_sim
    from source.tasks.blinkmimic.worker import plain_env_config

    from .core.config import parse_args
    from .core.train import train as run_training
    from .export import write_sim2real

    settings = parse_args([*extra, "--motion_dir", str(args.motion_dir), "--log_dir", str(args.output)])
    env_cfg = {"decimation": DECIMATION, "sim": asdict(make_sim(robot)),
               "robot": {**asdict(robot), "robot_cfg": asdict(robot.robot_cfg())}}
    for name, value in (("env", env_cfg), ("agent", vars(settings))):
        path = args.output / f"params/{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(plain_env_config(value), sort_keys=False))
    write_sim2real(args.output, settings.hist, settings.goal_frames, robot)
    run_training(settings, sim_class, robot.mjcf_path, PROCESS_START)


def evaluate(args, robot, sim_class):
    from .core.evaluate import evaluate as run_evaluation
    from .export import load_checkpoint

    result = run_evaluation(load_checkpoint(args.checkpoint), args.motion_dir, sim_class, robot.mjcf_path)
    result["checkpoint"] = str(args.checkpoint)
    (args.output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, clip in result["per_clip_precise"].items():
        print(f"{name}: {'FAILED' if clip['failed'] else 'completed'} {clip['survived_steps']}/{clip['full_reference_steps']}"
              f" steps, body position error {100 * clip['body_position_rmse_m']:.1f} cm,"
              f" normalized return {clip['norm_return']:.3f}", flush=True)


def play(args, robot, sim_class):
    from source.tasks.blinkmimic.viewer import run_viewer

    from .export import export_policy, load_checkpoint
    from .play import MimicNowPlayback

    print(f"[INFO] Exported policy: {export_policy(args.checkpoint, args.checkpoint.parent, robot, overwrite=True)}", flush=True)
    playback = MimicNowPlayback(load_checkpoint(args.checkpoint), args.motion_dir, sim_class, robot.mjcf_path)
    run_viewer(playback, args.checkpoint.name, port=args.port, num_steps=args.num_steps, label="MimicNow")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("mode", choices=("train", "evaluate", "play"))
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--motion-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--num-steps", type=int)
    args, extra = parser.parse_known_args()
    if extra and args.mode != "train":
        parser.error(f"Unsupported options: {' '.join(extra)}")
    robot = TASKS[args.task].robot_factory()
    from .simulator import simulator_class

    sim_class = simulator_class(robot)
    if args.mode == "train":
        train(args, extra, robot, sim_class)
    elif args.mode == "evaluate":
        evaluate(args, robot, sim_class)
    else:
        play(args, robot, sim_class)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
