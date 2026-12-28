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

"""MimicNow tracking simulator on MJLab, with BlinkMimic's scene, solver settings and K1 assets."""

import mujoco_warp as mjwarp
import torch
import warp as wp

from source.tasks.blinkmimic.runtime import prepare as prepare_blinkmimic

prepare_blinkmimic()

from blinkmimic.env import DECIMATION, TrackingSimulation, make_scene_cfg, make_sim  # noqa: E402
from mjlab.scene import Scene  # noqa: E402

from .core.env import FRICTION_RANGE, TrackingSim  # noqa: E402
from .core.robot import COM_BODY, JOINT_NAMES, NUM_J  # noqa: E402
from .core.rotations import mat_to_quat, quat_to_mat  # noqa: E402


class MjlabTrackingSim(TrackingSim):
    robot_spec = None  # set by simulator_class

    def _build(self, num_envs):
        dev, spec = self.device, self.robot_spec
        self.scene = Scene(make_scene_cfg(spec, num_envs), device=dev)
        self.sim = sim = TrackingSimulation(num_envs=num_envs, cfg=make_sim(spec), model=self.scene.compile(), device=dev)
        self.scene.initialize(mj_model=sim.mj_model, model=sim.model, data=sim.data)
        self.robot = robot = self.scene["robot"]
        if list(robot.joint_names) != JOINT_NAMES:
            raise ValueError(f"Unexpected K1 joint order: {robot.joint_names}")
        idx = robot.indexing
        self._root_q, self._root_v = idx.free_joint_q_adr, idx.free_joint_v_adr
        self._joint_q, self._joint_v = idx.joint_q_adr, idx.joint_v_adr
        self._com_body = idx.body_ids[robot.find_bodies(COM_BODY)[0][0]]
        sim.expand_model_fields(("body_ipos", "geom_friction"))
        self._default_com = sim.get_default_field("body_ipos")[self._com_body].clone()
        # The ground takes the lowest friction of the range: MuJoCo uses the larger value of a contact pair.
        ground = torch.nonzero(torch.as_tensor(sim.mj_model.geom_bodyid == 0, device=dev)).flatten()
        sim.model.geom_friction[:, ground, 0] = 1.0 if self.eval_mode else FRICTION_RANGE[0]

    def apply_physics(self):
        model = self.sim.model
        model.geom_friction[:, self.robot.indexing.geom_ids, 0] = self.xi[:, :1]
        model.body_ipos[:, self._com_body] = self._default_com + self.xi[:, 1 + NUM_J:]

    def state(self):
        # From qpos/qvel, which are current after a step; derived body poses lag one substep.
        root_q, root_v = self.sim.data.qpos[:, self._root_q], self.sim.data.qvel[:, self._root_v]
        R = quat_to_mat(root_q[:, 3:7])
        # A free joint has a world linear velocity and a root-frame angular velocity.
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        return (root_q[:, :3] - self.scene.env_origins, R, root_v[:, :3].clone(), w,
                self.sim.data.qpos[:, self._joint_q].clone(), self.sim.data.qvel[:, self._joint_v].clone())

    def _write_state(self, mask, p, R, v, w, q, qd):
        sim, rows = self.sim, mask[:, None]
        # Clear the solver warm start and controls of these worlds before the writes.
        sim._reset_mask.copy_(mask)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        qpos, qvel = sim.data.qpos, sim.data.qvel
        root_q = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        root_v = torch.cat((v, (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)), -1)
        for data, columns, value in ((qpos, self._root_q, root_q), (qvel, self._root_v, root_v),
                                     (qpos, self._joint_q, q), (qvel, self._joint_v, qd)):
            data[:, columns] = torch.where(rows, value, data[:, columns])

    def _advance(self, target):
        self.robot.set_joint_position_target(target)
        self.scene.write_data_to_sim()
        for _ in range(DECIMATION):
            self.sim.step()


def simulator_class(robot):
    return type("K1TrackingSim", (MjlabTrackingSim,), {"robot_spec": robot})
