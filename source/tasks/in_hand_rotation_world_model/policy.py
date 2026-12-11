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
#
# Additional notices:
# The actor network comes from Msornerrrr/in-hand-rotation-mjlab, licensed under the
# Apache License 2.0. See THIRD_PARTY_LICENSES.md for details.

"""Trained actor in torch for simulation and in numpy for deployment."""

import numpy as np
import torch
from in_hand_rotation_mjlab.world_model.policy import Actor


def load_actor(path) -> Actor:
    """Load an actor checkpoint in eval mode on the CPU."""
    actor = Actor.from_checkpoint(torch.load(path, map_location="cpu", weights_only=False))
    return actor.eval()


class NumpyPolicy:
    """Float64 numpy copy of the actor, as the deployment node runs it."""

    def __init__(self, actor: Actor):
        linear = [m for m in actor.net if isinstance(m, torch.nn.Linear)]
        if any(not isinstance(m, (torch.nn.Linear, torch.nn.ELU)) for m in actor.net):
            raise ValueError("only Linear + ELU actors can be exported")
        to_np = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
        self.weights = [to_np(m.weight) for m in linear]
        self.biases = [to_np(m.bias) for m in linear]
        self.mean = to_np(actor.norm.mean)
        self.std = np.sqrt(to_np(actor.norm.var) + actor.norm.eps)

    def __call__(self, obs):
        h = (obs - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w.T + b
            if i < len(self.weights) - 1:
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
        return np.tanh(h)
