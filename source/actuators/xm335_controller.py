# Author: Insu Park
# Description: Backend-neutral port of the fitted XM335 P/256 and voltage-slew contract.
import math
from bam.actuator import VoltageControlledActuator
from bam.parameter import Parameter

CONTRACT = "xm335_p256_slew_v1"

class TrainingOnlyBench:
    def __init__(self, log):
        raise ValueError("Use the frozen-URDF identification adapter for offline log replay.")

class XM335TrainingController(VoltageControlledActuator):
    def __init__(self):
        super().__init__(TrainingOnlyBench, vin=12.0, kp=200.0,
                         error_gain=4096.0/(2*math.pi*256*885),
                         max_pwm=1.0, max_current=None)
        self.pwm_slope = 255.0
        self.previous_voltage = 0.0

    def initialize(self):
        # These initial values/ranges reproduce the fitting adapter. JSON overwrites values.
        self.model.kt = Parameter(1.6, 0.1, 6.0)
        self.model.R = Parameter(4.0, 0.2, 30.0)
        self.model.armature = Parameter(0.001, 0.000001, 0.05)

    def reset(self):
        self.previous_voltage = 0.0

    def compute_control(self, q_target, q, dq, dt):
        target = super().compute_control(q_target, q, dq, dt)
        step = self.pwm_slope * 3.955 * dt
        self.previous_voltage = self.previous_voltage + self.backend.clamp(
            target - self.previous_voltage, -step, step)
        return self.previous_voltage

    def compute_torque(self, control, torque_enable, q, dq):
        torque = super().compute_torque(control, torque_enable, q, dq)
        # Supports NumPy and Torch without a CPU conversion.
        self.previous_voltage = self.previous_voltage * torque_enable
        return torque

    def get_extra_inertia(self):
        return self.model.armature.value

def register_xm335():
    from bam.actuators import actuators
    existing = actuators.get("xm335")
    if existing is not None and existing is not XM335TrainingController:
        raise RuntimeError("A different xm335 adapter is registered; resolve the conflict explicitly.")
    actuators["xm335"] = XM335TrainingController
