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

"""Train and play entry point; the learner runs in its own process (``worker``)."""

import argparse
import datetime
import importlib.metadata
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from source.tasks.blinkmimic.cli import (
    forward_worker_output,
    stop_worker,
    update_run_record,
    worker_environment,
)
from source.tasks.blinkmimic.runtime import ROOT
from source.utils.export_git_state import export_git_state, optional_git_metadata

from .config import TASKS
from .core import UPSTREAM_REVISION
from .prepare import LIBRARY_ROOT, prepare_library

LOG_ROOT = Path("logs/mimicnow")


def directory_checkpoint(directory):
    """The hand-in policy of a run, else its latest timed snapshot."""
    final = directory / "final.pt"
    if final.is_file():
        return final
    timed = sorted(p for p in directory.glob("at_*s.pt"))
    return timed[-1] if timed else None


def latest_checkpoint(log_root):
    for directory in sorted((p for p in Path(log_root).glob("*") if p.is_dir()), reverse=True):
        checkpoint = directory_checkpoint(directory)
        if checkpoint:
            return checkpoint
    raise ValueError(f"No saved policies in {log_root}; use --checkpoint or --checkpoint-dir")


def create_parser():
    parser = argparse.ArgumentParser(description="K1 MimicNow: world-model motion tracking within a wall-clock budget")
    parser.add_argument("task", choices=tuple(TASKS))
    parser.add_argument("--run-dir", type=Path, help="Output directory (default: logs/mimicnow/<task>/<timestamp>)")
    parser.add_argument("--cache-dir", type=Path, default=LIBRARY_ROOT / "cache",
                        help="Compiler caches shared by the runs (default: .mimicnow-data/cache)")
    parser.add_argument("--num-envs", "--num_envs", type=int, help="Training: parallel environments")
    parser.add_argument("--max-wall-seconds", type=float, default=900.,
                        help="Training: budget from process start to the saved policy (default: 900)")
    parser.add_argument("--checkpoint", type=Path, help="Play: policy file")
    parser.add_argument("--checkpoint-dir", type=Path, help="Play: run directory (default: the task's latest run)")
    parser.add_argument("--viewer", choices=("viser", "headless"), default="viser")
    parser.add_argument("--port", type=int, default=8080, help="Play: browser viewer port")
    parser.add_argument("--num-steps", type=int, help="Play: stop after this many policy steps")
    return parser


def run_worker(args, mode, motion_dir, output, flags):
    command = [sys.executable, "-u", "-m", "source.tasks.mimicnow.worker", mode, "--task", args.task,
               "--motion-dir", str(motion_dir), *flags]
    cache = args.cache_dir.resolve()
    environment = worker_environment(cache) | {
        "WARP_CACHE_PATH": str(cache / "warp"), "CUDA_CACHE_PATH": str(cache / "cuda"),
    }
    if output is None:
        return subprocess.run(command, cwd=ROOT, env=environment).returncode

    command += ["--output", str(output)]
    record_path, record = output / "run-record.json", {
        "task": args.task, "action": mode, "command": command, "motion_library": str(motion_dir),
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "repository_commit": optional_git_metadata(ROOT, "rev-parse", "HEAD"), "upstream": UPSTREAM_REVISION,
        "runtime": {name: importlib.metadata.version(name)
                    for name in ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang")},
    }
    code = None
    with (output / "console.log").open("x") as log, ThreadPoolExecutor(max_workers=1) as pool:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
        update_run_record(record_path, record, pid=child.pid, status="running")
        forwarding = pool.submit(forward_worker_output, child.stdout, log)
        try:
            code = child.wait()
        finally:
            stop_worker(child)
            forwarding.result()
            update_run_record(
                record_path, record, returncode=child.returncode,
                status="interrupted" if code is None else "failed" if code else "completed",
                finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            )
    return code


def run_training(args, extra):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = (args.run_dir or ROOT / LOG_ROOT / args.task / stamp).resolve()
    if output.exists():
        raise ValueError(f"The run directory already exists: {output}")
    task = TASKS[args.task]
    motion_dir = prepare_library(task.motion_paths, task.robot_factory())
    output.mkdir(parents=True)
    export_git_state(output, ROOT)
    flags = [*extra, "--max_wall_seconds", str(args.max_wall_seconds)]
    if args.num_envs is not None:
        flags += ["--num_envs", str(args.num_envs)]
    from source.utils.wandb_models import model_upload_run, upload_checkpoint

    with model_upload_run(output, args.task) as upload:
        code = run_worker(args, "train", motion_dir, output, flags)
        if code == 0 and upload is not None:
            upload_checkpoint(upload, output / "final.pt")
    if code == 0:
        print(f"[INFO] Trained policy: {output / 'final.pt'}", flush=True)
    return code


def run_playback(args):
    if args.checkpoint is None:
        args.checkpoint = (directory_checkpoint(args.checkpoint_dir) if args.checkpoint_dir
                           else latest_checkpoint(ROOT / LOG_ROOT / args.task))
    if args.checkpoint is None or not args.checkpoint.is_file():
        raise ValueError(f"No saved policy in {args.checkpoint or args.checkpoint_dir}")
    args.checkpoint = args.checkpoint.resolve()
    print(f"[INFO] Selected checkpoint: {args.checkpoint}", flush=True)
    task = TASKS[args.task]
    motion_dir = prepare_library(task.motion_paths, task.robot_factory())
    flags = ["--checkpoint", str(args.checkpoint)]
    if args.viewer == "headless":
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = (args.run_dir or args.checkpoint.parent / "play" / stamp).resolve()
        output.mkdir(parents=True)
        return run_worker(args, "evaluate", motion_dir, output, flags)
    flags += ["--port", str(args.port)]
    if args.num_steps is not None:
        flags += ["--num-steps", str(args.num_steps)]
    return run_worker(args, "play", motion_dir, None, flags)


def main(action="train", argv=None):
    parser = create_parser()
    args, extra = parser.parse_known_args(argv)
    if action == "play" and extra:
        parser.error(f"Unsupported options: {' '.join(extra)}")
    if action == "train":
        if args.checkpoint or args.checkpoint_dir:
            parser.error("--checkpoint and --checkpoint-dir are only for play; MimicNow runs start from scratch")
        from .core.config import build_parser

        # Learner options pass through; reject unknown ones before the motion library is built.
        _, unknown = build_parser().parse_known_args(["--motion_dir", "", *extra])
        if unknown or any(x.split("=", 1)[0] in ("--motion_dir", "--log_dir", "--max_wall_seconds") for x in extra):
            parser.error(f"Unsupported options: {' '.join(unknown or extra)}")
    try:
        code = run_training(args, extra) if action == "train" else run_playback(args)
    except ValueError as error:
        parser.error(str(error))
    raise SystemExit(code)
