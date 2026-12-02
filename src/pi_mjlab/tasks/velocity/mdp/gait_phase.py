"""Gait phase for the velocity task.

The phase is a clock in [0, 1) that runs inside the environment. The policy
sets how fast it runs: the policy gets one extra action dimension, and this
action sets the clock frequency between ``freq_min`` and ``freq_max`` Hz. The
actor and the critic see the phase as (sin, cos). The left foot swings in the
first half of the cycle and the right foot swings in the second half, so the
reference gait is left-right symmetric by construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class GaitPhaseActionCfg(ActionTermCfg):
    """Config of the gait phase action term (one action dimension)."""

    freq_min: float = 1.0
    """Clock frequency in Hz for a policy action of -inf."""
    freq_max: float = 2.0
    """Clock frequency in Hz for a policy action of +inf. A curriculum can raise
    it during training (``gait_frequency_range``)."""
    freq_start: float = 1.5
    """Clock frequency in Hz for a policy action of 0."""
    command_name: str = "twist"
    """Velocity command. When all three components are zero, the clock pauses."""
    stand_threshold: float = 1e-3
    """Command magnitude below which the robot stands (as for the stand flag)."""

    def build(self, env: "ManagerBasedRlEnv") -> "GaitPhaseAction":
        return GaitPhaseAction(self, env)


class GaitPhaseAction(ActionTerm):
    """Gait clock. Action 0 gives ``freq_start``; ``tanh`` bounds the frequency
    (see ``gait_frequency_from_action``).

    When the robot stands (all velocity commands zero), the clock runs on to the
    next double support phase (phase 0 or 0.5, both feet on the ground) and
    pauses there. When a non-zero command comes back, the clock starts again
    from that double support phase.
    """

    def __init__(self, cfg: GaitPhaseActionCfg, env: "ManagerBasedRlEnv"):
        super().__init__(cfg, env)
        self._raw_action = torch.zeros((self.num_envs, 1), device=self.device)
        self.frequency = torch.full((self.num_envs,), cfg.freq_start, device=self.device)
        self.phase = torch.rand(self.num_envs, device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        return self._raw_action

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_action[:] = actions
        self.frequency = gait_frequency_from_action(
            actions[:, 0], self.cfg.freq_min, self.cfg.freq_start, self.cfg.freq_max
        )
        advanced = self.phase + self.frequency * self._env.step_dt
        command = self._env.command_manager.get_command(self.cfg.command_name)
        assert command is not None, f"Command '{self.cfg.command_name}' not found."
        stand = command[:, :3].abs().amax(dim=1) < self.cfg.stand_threshold
        # Next double support phase at or after the current phase (0.5 steps).
        next_double_support = torch.ceil(self.phase / 0.5) * 0.5
        advanced = torch.where(stand, torch.minimum(advanced, next_double_support), advanced)
        self.phase = advanced % 1.0

    def apply_actions(self) -> None:
        # The phase only changes the clock. No joint target comes from it.
        pass

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> dict[str, float]:
        if env_ids is None:
            env_ids = slice(None)
        self._raw_action[env_ids] = 0.0
        self.frequency[env_ids] = self.cfg.freq_start
        # A random start phase, so that the envs do not all step in unison.
        count = self.phase[env_ids].shape[0]
        self.phase[env_ids] = torch.rand(count, device=self.device)
        return {}


def gait_frequency_from_action(
    action: torch.Tensor, freq_min: float, freq_start: float, freq_max: float
) -> torch.Tensor:
    """Clock frequency in Hz for a gait action.

    Below 0: ``freq_start + down * tanh(action)``. Above 0:
    ``freq_start + up * tanh(action * down / up)``, with ``down`` = start - min
    and ``up`` = max - start. The slope at 0 is ``down`` on the two sides and
    does not change with ``freq_max``. Thus, a higher ``freq_max`` keeps the
    frequency of small actions. With ``up`` = ``down``, this is the symmetric
    mapping ``mid + half * tanh(action)``.
    """
    down = freq_start - freq_min
    up = freq_max - freq_start
    below = freq_start + down * torch.tanh(action)
    above = freq_start + up * torch.tanh(action * down / up)
    return torch.where(action > 0, above, below)


def gait_frequency_range(
    env: "ManagerBasedRlEnv",
    env_ids: torch.Tensor,
    stages: list[dict],
    action_name: str = "gait_phase",
) -> dict[str, torch.Tensor]:
    """Curriculum: set ``freq_max`` of the gait action from the step count."""
    del env_ids  # Unused.
    cfg = env.action_manager.get_term(action_name).cfg
    for stage in stages:
        if env.common_step_counter >= stage["step"]:
            cfg.freq_max = stage["freq_max"]
    return {"freq_max": torch.tensor(cfg.freq_max)}


def gait_phase_obs(env: "ManagerBasedRlEnv", action_name: str = "gait_phase") -> torch.Tensor:
    """(sin, cos) of the gait phase. Shape [B, 2]."""
    phase = env.action_manager.get_term(action_name).phase
    angle = 2.0 * math.pi * phase
    return torch.stack((torch.sin(angle), torch.cos(angle)), dim=1)


def gait_reference_height(phase: torch.Tensor, peak_height: float) -> torch.Tensor:
    """Reference sole height of the (left, right) foot. Shape [B, 2].

    A half-sine bump: the left foot is in swing for phase 0 to 0.5, the right
    foot for phase 0.5 to 1. The foot is on the ground in the other half.
    """
    angle = 2.0 * math.pi * phase
    left = torch.clamp(torch.sin(angle), min=0.0)
    right = torch.clamp(-torch.sin(angle), min=0.0)
    return peak_height * torch.stack((left, right), dim=1)


def stand_flag_obs(
    env: "ManagerBasedRlEnv", command_name: str = "twist", threshold: float = 1e-3
) -> torch.Tensor:
    """1 if all three velocity commands are zero (stand still), else 0. Shape [B, 1]."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    return (torch.abs(command[:, :3]).amax(dim=1) < threshold).float().unsqueeze(1)


def gait_foot_height_penalty(
    env: "ManagerBasedRlEnv",
    height_sensor_name: str,
    command_name: str,
    peak_height: float = 0.03,
    command_threshold: float = 0.05,
    low_speed_threshold: float = 0.3,
    low_speed_scale: float = 1.0,
    action_name: str = "gait_phase",
) -> torch.Tensor:
    """Penalty for a foot that is lower than the reference height of the phase.

    Per foot, the shortfall is divided by the peak height and squared, so a foot
    that stays on the ground at the swing peak costs 1. The sensor frames are
    ordered (left, right). Off when the command is close to zero (standing).
    For a command between ``command_threshold`` and ``low_speed_threshold``
    (very low translation and rotation speed), the penalty is multiplied by
    ``low_speed_scale``, so that the robot steps clearly at low speeds.
    """
    phase = env.action_manager.get_term(action_name).phase
    reference = gait_reference_height(phase, peak_height)  # [B, 2]
    height = env.scene[height_sensor_name].data.heights  # [B, 2]
    shortfall = torch.clamp(reference - height, min=0.0) / peak_height
    cost = torch.sum(torch.square(shortfall), dim=1)

    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    moving = (total_command > command_threshold).float()
    low_speed = (total_command < low_speed_threshold).float()
    scale = 1.0 + (low_speed_scale - 1.0) * low_speed
    return cost * moving * scale


def gait_frequency_penalty(
    env: "ManagerBasedRlEnv", action_name: str = "gait_phase"
) -> torch.Tensor:
    """Penalty for a high gait clock frequency. Shape [B].

    The value is 0 at the lowest frequency and 1 at the highest frequency, so
    the policy does not keep the clock at the maximum without need.
    """
    term = env.action_manager.get_term(action_name)
    cfg = term.cfg
    return (term.frequency - cfg.freq_min) / (cfg.freq_max - cfg.freq_min)
