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
# Authors: Woojin Wie, Kiwoong Park

"""BlinkMimic K1 configuration with the Rev2 asset."""

from ..k1_rev1.robot_spec import TRACKED_BODIES as TRACKED_BODIES, make_k1_spec, tracking_pose


def load_collision_spec():
    from source.assets.robots.ai_sapiens.k1_rev2 import load_k1_rev2_spec

    spec = load_k1_rev2_spec()
    # Simplify collision hulls while preserving foot contact and visual meshes.
    foot_meshes = {f"{side}_ankle_roll_link_collision" for side in ("left", "right")}
    for mesh in spec.meshes:
        if mesh.name.endswith("_collision") and mesh.name not in foot_meshes:
            mesh.maxhullvert = 64
    return spec


def robot_cfg():
    from source.assets.robots.ai_sapiens.k1_rev2 import get_k1_rev2_cfg

    cfg = tracking_pose(get_k1_rev2_cfg())
    cfg.spec_fn = load_collision_spec
    return cfg


def make_robot():
    from source.assets.robots.ai_sapiens.k1_rev2 import K1_REV2_XML_PATH

    return make_k1_spec("k1_rev2", K1_REV2_XML_PATH, robot_cfg)
