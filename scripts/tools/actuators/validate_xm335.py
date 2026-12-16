"""Run the Cyclo Duck step/reversal/sine check on an XM335 rig or the HX5 hand."""

import argparse
import copy
import csv
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from bam.model import load_model
from bam.mujoco import MujocoController
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from source.actuators.bam import XM335BamActuatorCfg
from source.assets.robots.robotis_hand import (
    get_hx5_d20_left_rev2_cfg,
    get_hx5_d20_right_rev2_cfg,
)
from source.assets.robots.robotis_hand.hx5_d20_left_rev2 import HX5_D20_LEFT_REV2_JOINTS
from source.assets.robots.robotis_hand.hx5_d20_right_rev2 import HX5_D20_RIGHT_REV2_JOINTS

DT = 0.005
HAND_CONFIGS = {"left": get_hx5_d20_left_rev2_cfg, "right": get_hx5_d20_right_rev2_cfg}
HAND_JOINTS = {"left": HX5_D20_LEFT_REV2_JOINTS, "right": HX5_D20_RIGHT_REV2_JOINTS}


def rig_config(path: Path) -> EntityCfg:
    """Use the rig's URDF inertias and joint frame for a free-space comparison."""
    root = ET.parse(path).getroot()
    for link in root.findall("link"):
        for geometry in link.findall("visual") + link.findall("collision"):
            link.remove(geometry)
    moving = [j for j in root.findall("joint") if j.get("type") != "fixed"]
    if len(moving) != 1 or moving[0].get("name") != "XM335_JOINT":
        raise ValueError("Expected the single XM335_JOINT testbench URDF")
    xml = ET.tostring(root, encoding="unicode")
    return EntityCfg(
        spec_fn=lambda: mujoco.MjSpec.from_string(xml),
        articulation=EntityArticulationInfoCfg(
            actuators=(XM335BamActuatorCfg(target_names_expr=("XM335_JOINT",)),)
        ),
        init_state=EntityCfg.InitialStateCfg(joint_pos={".*": 0.0}),
    )


def target_at(time_s):
    if time_s < 0.5:
        return 0.0
    if time_s < 2.0:
        return 0.35
    if time_s < 3.5:
        return -0.35
    return 0.2 * np.sin(np.pi * (time_s - 3.5))


def check_controller_state(scene, entity, actuator):
    """Exercise separate joint/world histories without advancing the mechanics."""
    entity.reset()
    position = entity.data.joint_pos
    # Distinct offsets at each joint and opposite directions in the two worlds.
    offsets = torch.linspace(0.02, 0.08, position.shape[1], device=position.device)
    delta = torch.stack((offsets, -offsets))
    entity.set_joint_position_target(position + delta)
    scene.write_data_to_sim()
    voltage = actuator.previous_voltage.clone()
    expected = delta * (12 * 200 * 4096 / (2 * np.pi * 256 * 885))
    torch.testing.assert_close(voltage, expected, rtol=1e-5, atol=1e-6)
    entity.reset(torch.tensor([0], device=position.device))
    torch.testing.assert_close(actuator.previous_voltage[0], torch.zeros_like(voltage[0]))
    torch.testing.assert_close(actuator.previous_voltage[1], voltage[1])


def friction_grid_difference(actuator, reference, device):
    """Compare the pinned GPU and identification CPU M6 laws on Duck's 75 points."""
    torques = torch.tensor([-0.5, -0.2, 0, 0.2, 0.5], device=device)
    speeds = torch.tensor([-3.0, 0, 3.0], device=device)
    motor, load, speed = torch.meshgrid(torques, torques, speeds, indexing="ij")
    stribeck = torch.exp(-(speed.abs() / reference.dtheta_stribeck.value) ** reference.alpha.value)
    gpu = actuator._compute_friction_budget(motor, load, stribeck)
    cpu, _ = reference.compute_frictions(motor.cpu().numpy(), load.cpu().numpy(), speed.cpu().numpy())
    return np.max(np.abs(gpu.cpu().numpy() - cpu))


@torch.inference_mode()
def validate(rig_urdf: Path | None, output: Path, hand: str = "right"):
    cfg = rig_config(rig_urdf) if rig_urdf else HAND_CONFIGS[hand]()
    scene = Scene(SceneCfg(num_envs=2, terrain=None, entities={"robot": cfg}), "cuda:0")
    sim = Simulation(2, SimulationCfg(mujoco=MujocoCfg(
        timestep=DT, integrator="implicitfast", cone="elliptic", impratio=10.0,
        gravity=(0.0, 0.0, -9.80665),
    )), spec=scene.spec, device="cuda:0")
    scene.initialize(sim.mj_model, sim.model, sim.data)
    sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
    entity = scene["robot"]
    actuator, = entity.actuators
    model = copy.copy(sim.mj_model)
    cpu = mujoco.MjData(model)
    expected = ("XM335_JOINT",) if rig_urdf else HAND_JOINTS[hand]
    assert tuple(actuator.target_names) == expected and model.nu == len(expected)
    names = [model.actuator(i).name for i in range(model.nu)]
    bam = load_model(actuator.cfg.json_path)
    if not rig_urdf:
        assert not model.jnt_actfrclimited.any()
        motor_limit = actuator.cfg.vin * bam.kt.value / bam.R.value
        assert model.actuator_forcelimited.all()
        np.testing.assert_allclose(model.actuator_forcerange, np.tile([-motor_limit, motor_limit], (model.nu, 1)))
    np.testing.assert_allclose(model.dof_armature, bam.armature.value)
    ref = MujocoController(bam, names, model, cpu)
    ref.last_ts = -DT
    mujoco.mj_forward(model, cpu)
    sim.forward()
    targets = torch.zeros((2, model.nu), device="cuda:0")
    rows = []
    for k in range(1200):
        goal = target_at(k * DT)
        targets[:, 0] = goal
        entity.set_joint_position_target(targets)
        scene.write_data_to_sim()
        ref.set_q_target(names[0], goal)
        ref.update()
        sim.step()
        scene.update(dt=DT)
        mujoco.mj_step(model, cpu)
        q = entity.data.joint_pos
        torch.testing.assert_close(q[0], q[1], rtol=1e-5, atol=1e-5)
        if not torch.isfinite(q).all() or not torch.isfinite(sim.data.ctrl[:]).all():
            raise FloatingPointError(f"Invalid state or control at step {k}")
        rows.append(((k + 1) * DT, goal, cpu.qpos[0], q[0, 0].item(),
                     actuator.previous_voltage[0, 0].item(),
                     sim.data.ctrl[0, 0].item(), sim.data.qfrc_actuator[0, 0].item()))
    check_controller_state(scene, entity, actuator)
    grid_difference = friction_grid_difference(actuator, bam, targets.device)
    print(f"75-point CPU/GPU M6 dry-friction budget max difference: {grid_difference:.6g} Nm")
    values = np.asarray(rows)
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite position, voltage or torque in time series")
    if not rig_urdf:
        requested = values[:, 5]
        applied = values[:, 6]
        np.testing.assert_allclose(applied, np.clip(requested, -motor_limit, motor_limit), atol=1e-6)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("time_s", "target_rad", "cpu_rad", "gpu_rad", "voltage_V",
                         "motor_torque_Nm", "applied_torque_Nm"))
        writer.writerows(rows)
    error = values[:, 2] - values[:, 3]
    print(f"{model.nu} actuators, 2 worlds, 1200 steps. CPU/GPU angle RMSE "
          f"{np.sqrt(np.mean(error**2)):.6g} rad, max {np.abs(error).max():.6g} rad.")
    print(f"Peak motor/applied torque {np.abs(values[:, 5:]).max(axis=0)} Nm. CSV: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--hand", choices=HAND_CONFIGS, default="right", help="HX5 hand (default: right)")
    selection.add_argument("--rig-urdf", type=Path, help="Single-joint URDF; default is the right hand")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV for the driven joint")
    args = parser.parse_args()
    validate(args.rig_urdf, args.output, args.hand)
