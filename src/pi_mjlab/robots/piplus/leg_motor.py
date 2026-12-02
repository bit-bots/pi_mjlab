"""Leg motor of the Pi Plus: DC motor with a driving-side torque-speed limit."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.entity import Entity


def drive_limited_clip(
    effort: torch.Tensor,
    saturation_effort: torch.Tensor,
    velocity_limit: torch.Tensor,
    force_limit: torch.Tensor,
    vel: torch.Tensor,
) -> torch.Tensor:
    """Clip the motor torque to the torque-speed limit of the leg motors.

    The limit falls linearly from ``saturation_effort`` at zero speed to zero at
    ``velocity_limit`` and acts on the driving side only (torque and joint speed
    with the same sign). It never becomes negative: above the no-load speed the
    motor gives no driving torque, but it does not brake by itself (the DC motor
    of mjlab would). A braking torque is limited to ``force_limit`` at every
    speed. ``force_limit`` bounds both sides.
    """
    drive = (saturation_effort * (1.0 - vel / velocity_limit)).clamp(min=0.0)
    brake = (saturation_effort * (1.0 + vel / velocity_limit)).clamp(min=0.0)
    max_effort = torch.minimum(drive, force_limit)
    min_effort = -torch.minimum(brake, force_limit)
    return torch.clamp(effort, min=min_effort, max=max_effort)


class LegMotorActuator(DcMotorActuator):
    """``DcMotorActuator`` with ``drive_limited_clip`` as its torque limit.

    It keeps the stateless control law of mjlab, so mjlab fuses it with the
    other actuators of its type.
    """

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        return drive_limited_clip(
            torque,
            params["saturation_effort"],
            params["velocity_limit_motor"],
            params["force_limit"],
            cmd.vel,
        )


@dataclass(kw_only=True)
class LegMotorActuatorCfg(DcMotorActuatorCfg):
    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> LegMotorActuator:
        return LegMotorActuator(self, entity, target_ids, target_names)
