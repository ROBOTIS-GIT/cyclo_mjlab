"""Open a two-hand HX5 BAM joint sweep, or verify one sweep with --headless."""

import argparse
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import get_args

import mujoco
import mujoco.viewer
import numpy as np
import torch
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.visualize_robot import _check_hand_viewer_glx
from source.assets.robots.robotis_hand import (
    HandActuator,
    get_hx5_d20_left_rev2_cfg,
    get_hx5_d20_right_rev2_cfg,
)

DT = 0.005
STEPS_PER_JOINT = 240  # Smoothly move out and return in 1.2 simulated seconds.
PALM_HEIGHT = 0.04  # Wrist base height in world coordinates (m).


def add_viewer_background(spec: mujoco.MjSpec) -> None:
    spec.add_texture(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=(0.34, 0.43, 0.51), rgb2=(0.66, 0.72, 0.76), width=128, height=768)
    spec.add_texture(name="work_surface", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=(0.40, 0.47, 0.51),
                     rgb2=(0.43, 0.50, 0.54), width=128, height=128)
    material = spec.add_material(name="work_surface", texuniform=True, texrepeat=(5, 5),
                                 specular=0.05, reflectance=0.0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "work_surface"
    spec.worldbody.add_geom(name="viewer_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            pos=(0, 0, -0.055), size=(0, 0, 0.05), material="work_surface",
                            contype=0, conaffinity=0)
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=(-0.4, 0.3, 1.0),
                             dir=(0.4, -0.3, -1.0), diffuse=(0.45, 0.43, 0.40), specular=(0.1,) * 3)


def grid_offsets(num_envs: int) -> np.ndarray:
    # A palm-up pair is wider than it is long. Center the grid on the camera.
    cols = math.ceil(math.sqrt(0.6 * num_envs))
    rows = math.ceil(num_envs / cols)
    row, col = np.divmod(np.arange(num_envs), cols)
    return np.column_stack(((0.5 * (rows - 1) - row) * 0.34,
                            (0.5 * (cols - 1) - col) * 0.80, np.zeros(num_envs)))


@torch.inference_mode()
def run(headless: bool, num_envs: int = 1, actuator: HandActuator = "bam") -> None:
    if not headless:
        _check_hand_viewer_glx()

    left = get_hx5_d20_left_rev2_cfg(actuator=actuator)
    right = get_hx5_d20_right_rev2_cfg(actuator=actuator)
    drive_name = "XM335 BAM" if actuator == "bam" else "XML position servo"
    left.init_state.pos = (0.0, 0.20, PALM_HEIGHT)
    right.init_state.pos = (0.0, -0.20, PALM_HEIGHT)
    # Both models use +X for the palm normal and +Z along the extended fingers.
    # Swap those axes so the palms face up and the fingers point forward (+X).
    left.init_state.rot = right.init_state.rot = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
    scene = Scene(SceneCfg(num_envs=num_envs, terrain=None, entities={"left": left, "right": right},
                           spec_fn=None if headless else add_viewer_background), "cuda:0")
    # Allow room for joint limits and simultaneous finger contacts in each world.
    sim = Simulation(num_envs, SimulationCfg(njmax=128, mujoco=MujocoCfg(
        timestep=DT, integrator="implicitfast", cone="elliptic", impratio=10.0,
    )), spec=scene.spec, device="cuda:0")
    scene.initialize(sim.mj_model, sim.model, sim.data)
    if actuator == "bam":
        sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
    sim.forward()

    model = sim.mj_model
    hands = [scene["left"], scene["right"]]
    nj = len(hands[0].joint_names)
    for hand in hands:
        drive, = hand.actuators
        if len(drive.target_names) != nj or drive.command_field != "position":
            raise RuntimeError(f"Expected {nj} position-controlled joints for {drive_name}")
    # Use each hand's own signed range. Several left-hand joints flex towards negative angles.
    joint_ids = np.array([hand.indexing.joint_ids.cpu().numpy() for hand in hands])
    limits = model.jnt_range[joint_ids]
    lower, upper = limits[..., 0], limits[..., 1]
    far_end = np.where(np.abs(lower) > np.abs(upper), lower, upper)
    symmetric_right = np.isclose(-lower[1], upper[1])
    far_end[1, symmetric_right] = lower[1, symmetric_right]
    amplitudes = np.clip(0.8 * far_end, -1.05, 1.05)
    targets = [torch.zeros_like(hand.data.joint_pos) for hand in hands]
    fractions = np.sin(np.linspace(0.0, np.pi, STEPS_PER_JOINT)) ** 2
    goals = amplitudes[:, :, None] * fractions
    gpu_goals = torch.as_tensor(goals, device=targets[0].device, dtype=targets[0].dtype)
    model.vis.headlight.ambient[:] = (0.5, 0.5, 0.5)
    model.vis.headlight.diffuse[:] = (0.9, 0.9, 0.9)
    view_data = mujoco.MjData(model)
    display = nullcontext(None) if headless else mujoco.viewer.launch_passive(
        model, view_data, show_left_ui=False, show_right_ui=False
    )

    with display as viewer:
        if viewer is not None:
            offsets = grid_offsets(num_envs)
            extra_data = mujoco.MjData(model)
            perturb = mujoco.MjvPerturb()
            palm_positions = view_data.mocap_pos.copy()
            view_data.mocap_pos[:] = palm_positions + offsets[0]
            mujoco.mj_forward(model, view_data)
            with viewer.lock():
                viewer.cam.lookat[:] = (0.10, 0.0, PALM_HEIGHT)
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 0, -70, 0.60
                viewer.opt.geomgroup[3] = 0
                if num_envs > 1:
                    depth, width, _ = np.ptp(offsets, axis=0)
                    viewer.cam.elevation = -85
                    viewer.cam.distance = max((depth + 0.34) * 1.5, (width + 0.80) * 1.05)
                    viewer.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                    visible_geoms = np.count_nonzero(viewer.opt.geomgroup[model.geom_group])
                    # The viewer renders the static floor once, with the first pair.
                    if 1 + num_envs * (visible_geoms - 1) > viewer.user_scn.maxgeom:
                        raise ValueError("Too many hand meshes for the native viewer; reduce --num-envs")
        while viewer is None or viewer.is_running():
            for j in range(nj):
                names = [hand.joint_names[j] for hand in hands]
                addresses = model.jnt_qposadr[joint_ids[:, j]]
                start = sim.data.qpos.cpu().numpy()[:, addresses].copy()
                peak_travel = np.zeros_like(start)
                for target in targets:
                    target.zero_()
                deadline = time.monotonic()
                for step in range(STEPS_PER_JOINT):
                    for side, hand in enumerate(hands):
                        targets[side][:, j].copy_(gpu_goals[side, j, step])
                        hand.set_joint_position_target(targets[side])
                    scene.write_data_to_sim()
                    sim.step()
                    scene.update(dt=DT)

                    if step % 8 == 0 or step == STEPS_PER_JOINT - 1:
                        qpos = sim.data.qpos.cpu().numpy()
                        if not np.isfinite(qpos).all():
                            raise FloatingPointError(f"Invalid joint state at {names}")
                        actual = qpos[:, addresses]
                        peak_travel = np.maximum(peak_travel, (actual - start) * np.sign(amplitudes[:, j]))
                        if viewer is not None:
                            if not viewer.is_running():
                                return
                            with viewer.lock():
                                view_data.qpos[:] = qpos[0]
                                view_data.time = sim.data.time[0].item()
                                mujoco.mj_forward(model, view_data)
                                viewer.user_scn.ngeom = 0
                                for pose, offset in zip(qpos[1:], offsets[1:], strict=True):
                                    extra_data.qpos[:] = pose
                                    extra_data.mocap_pos[:] = palm_positions + offset
                                    mujoco.mj_kinematics(model, extra_data)
                                    mujoco.mjv_addGeoms(model, extra_data, viewer.opt, perturb,
                                                       mujoco.mjtCatBit.mjCAT_DYNAMIC, viewer.user_scn)
                            viewer.set_texts((None, None, f"{drive_name}   {j + 1}/{nj}\n" + "\n".join(names),
                                              f"pair 1/{num_envs}: target / measured (deg)\n"
                                              f"{math.degrees(goals[0, j, step]):+.0f} / {math.degrees(actual[0, 0]):+.0f}\n"
                                              f"{math.degrees(goals[1, j, step]):+.0f} / {math.degrees(actual[0, 1]):+.0f}"))
                            viewer.sync()
                            time.sleep(max(0.0, deadline + (step + 1) * DT - time.monotonic()))

                print(f"{names[0]} / {names[1]}: minimum travel across pairs "
                      f"{np.degrees(peak_travel.min(axis=0)).round(1)} deg",
                      flush=True)
                if (peak_travel < math.radians(2)).any():
                    raise RuntimeError(f"Less than 2 degrees of motion towards the command at {names}")
            print(f"PASS: all {40 * num_envs} {drive_name} joints moved towards their commands.", flush=True)
            if headless:
                return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true", help="Verify one full sweep without opening a window")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel left/right hand pairs")
    parser.add_argument("--actuator", choices=get_args(HandActuator), default="bam",
                        help="Actuator model for both hands (default: bam)")
    args = parser.parse_args()
    if args.num_envs < 1:
        parser.error("--num-envs must be at least 1")
    run(args.headless, args.num_envs, args.actuator)
