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

"""Prepare the MimicNow motion library of a task (see ``core.library``)."""

import argparse

from source.tasks.blinkmimic.runtime import ROOT, prepare as prepare_blinkmimic
from source.utils.motion_paths import resolve_motion_files

LIBRARY_ROOT = ROOT / ".mimicnow-data"


def clip_loader(robot):
    """BlinkMimic's exact-state K1 reference reader."""
    prepare_blinkmimic()
    from source.tasks.blinkmimic.reference.motion import load_exact

    return lambda path: load_exact(path, robot.joint_names, mjcf_path=robot.mjcf_path)


def prepare_library(motion_paths, robot, library_root=LIBRARY_ROOT):
    from .core import library

    files = resolve_motion_files(motion_paths)
    return library.prepare(library_root, robot.name, files, robot.mjcf_path, clip_loader(robot))


def main():
    from .config import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    args = parser.parse_args()
    task = TASKS[args.task]
    print(prepare_library(task.motion_paths, task.robot_factory()))


if __name__ == "__main__":
    main()
