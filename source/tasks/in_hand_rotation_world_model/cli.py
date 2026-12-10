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

"""Command line of the InHandRotationWorldModel tasks: train, play and export."""

import argparse
from datetime import datetime
from pathlib import Path

from . import LOG_ROOT, require_third_party
from .config import TASKS
from .hand import FIRMWARE_KP


def main(action, argv):
    """Run a train, play or export command."""
    require_third_party()
    parser = argparse.ArgumentParser(prog=f"{action}.py")
    parser.add_argument("task", choices=sorted(TASKS))
    if action == "train":
        from .train import add_arguments, train

        add_arguments(parser)
        parser.add_argument("--check", action="store_true",
                            help="instead of training: compare the world-model rewards with the environment's on the CPU")
        args = parser.parse_args(argv)
        if args.check:
            from .train import check

            return check(TASKS[args.task])
        args.out = args.out or str(LOG_ROOT / args.task / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        train(TASKS[args.task], args)
    elif action == "play":
        parser.add_argument("checkpoint", help="ckpt/actor_*.pt")
        parser.add_argument("--envs", type=int, default=16)
        parser.add_argument("--kp", default=f"{FIRMWARE_KP:.0f}",
                            help="comma-separated BAM firmware P gains (a video uses the first)")
        parser.add_argument("--seconds", type=float, default=20.0)
        parser.add_argument("--seed", type=int, default=7)
        parser.add_argument("--json", default=None, help="write the metrics here")
        parser.add_argument("--video", default=None, help="record one rollout to this mp4 instead of evaluating")
        args = parser.parse_args(argv)
        kps = [float(k) for k in args.kp.split(",")]
        if args.video:
            from .play import record_video

            record_video(TASKS[args.task], args.checkpoint, args.video, args.seconds, args.seed, kps[0])
        else:
            from .play import evaluate

            evaluate(TASKS[args.task], args.checkpoint, args.envs, kps, args.seconds, args.seed, args.json)
    elif action == "export":
        parser.add_argument("checkpoint", help="ckpt/actor_*.pt")
        parser.add_argument("--out", help="write the legacy NumPy deployment file at this path")
        parser.add_argument("--run-dir", type=Path, help="run containing args.json (default: parent of ckpt/)")
        parser.add_argument("--candidates", type=int, default=24)
        parser.add_argument("--kp", type=float, default=FIRMWARE_KP)
        parser.add_argument("--video-s", type=float, default=60.0, help="0: no video")
        parser.add_argument("--start", type=int, nargs=2, default=None, metavar=("STATE", "STEP"))
        args = parser.parse_args(argv)
        if args.out is not None:
            from .export import export

            if args.run_dir is not None:
                parser.error("--run-dir is only used for PT/ONNX export")
            return export(TASKS[args.task], args.checkpoint, args.out, args.candidates, args.kp,
                          video_s=args.video_s, start=args.start)
        from .policy_bundle import export_run_policy

        checkpoint = Path(args.checkpoint).expanduser().resolve()
        run_dir = args.run_dir or checkpoint.parent.parent
        export_run_policy(TASKS[args.task], checkpoint, run_dir.expanduser(), kp=args.kp)
    else:
        raise SystemExit(f"unknown action {action!r}")
