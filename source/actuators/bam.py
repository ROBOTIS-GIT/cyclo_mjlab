# Author: Insu Park
"""MJLab integration for the hardware-fitted XM335 M6 position servo."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
import torch
from bam.mjlab import BamActuator, BamActuatorCfg
from .xm335_controller import CONTRACT, register_xm335

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def prepare_xm335_bam_fields(env: "ManagerBasedRlEnv", env_ids: torch.Tensor | None) -> None:
    """MJLab startup event for tasks with at least one BAM-driven hand."""
    fields = ("dof_frictionloss", "dof_damping")
    env.sim.expand_model_fields(tuple(name for name in fields if name not in env.sim.expanded_fields))


class XM335BamActuator(BamActuator):
    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        # Independent state per environment AND joint, including before the first step.
        self._bam_model.actuator.previous_voltage = torch.zeros_like(self._prev_motor_torque)

    @property
    def previous_voltage(self) -> torch.Tensor:
        """Output voltage [V] of each world and joint after a control update."""
        return self._bam_model.actuator.previous_voltage

    def reset(self, env_ids=None):
        super().reset(env_ids)
        act = self._bam_model.actuator
        if isinstance(act.previous_voltage, torch.Tensor):
            if env_ids is None:
                act.previous_voltage.zero_()
            else:
                act.previous_voltage[env_ids] = 0.0
        else:
            act.reset()

@dataclass(kw_only=True)
class XM335BamActuatorCfg(BamActuatorCfg):
    json_path: str = str(Path(__file__).parent / "params" / "xm335_m6_fitted_robotis.json")
    vin: float | None = 12.0
    kp_fw: float | None = 200.0

    def __post_init__(self):
        super().__post_init__()
        if self.json_path is None:
            raise ValueError("Use the supplied custom JSON, not a bundled XL330 model.")
        params = json.loads(Path(self._resolved_json_path).read_text())
        if (params.get("actuator") != "xm335" or params.get("model") != "m6"
                or params.get("controller_contract") != CONTRACT):
            raise ValueError("JSON is not the fitted XM335 M6 controller contract.")
        if params.get("q_offset") != 0:
            raise ValueError("This transfer assumes the fitted q_offset=0.")
        for key in ("kt", "R", "armature", "dtheta_stribeck", "alpha"):
            if not math.isfinite(params[key]) or params[key] <= 0:
                raise ValueError(f"Invalid {key}")
        if self.vin != 12.0 or self.kp_fw is None or not 50 <= self.kp_fw <= 300:
            raise ValueError("Start with 12 V and a gain inside the measured 50..300 range.")
        # Start with the nominal model; add and validate DR separately.
        if self.vin_range is not None or self.vin_drop_gain_range is not None:
            raise ValueError("Disable voltage randomization for the initial transfer.")
        register_xm335()

    def build(self, entity, target_ids, target_names):
        return XM335BamActuator(self, entity, target_ids, target_names)
