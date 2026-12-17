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

"""Trained actor loading."""

import torch

from .networks import Actor


def load_actor(path) -> Actor:
    """Load an actor checkpoint in eval mode on the CPU."""
    actor = Actor.from_checkpoint(torch.load(path, map_location="cpu", weights_only=False))
    return actor.eval()
