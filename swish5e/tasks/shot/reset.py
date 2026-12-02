"""Resetter for the shot task: place the hoop and plan the baseline throw."""

import math
from typing import Any

from reaf.simulation.torch import environment
from reaf.simulation.torch import noise
import torch

from swish5e.baseline import throw_model


class ShotResetter(environment.EnvironmentReset):
  """Samples a hoop position and loads the baseline throw for it."""

  def __init__(
      self,
      base_pos: tuple[float, float, float],
      distance_range: tuple[float, float],
      bearing_range: tuple[float, float],
      height_range: tuple[float, float],
      launch_angle: float,
      speed_scale: float = 1.0,
      approach_range: tuple[float, float] = (0.0, 0.0),
  ):
    """Initializes the resetter.

    Args:
      base_pos: Robot base position in the world.
      distance_range: Horizontal distance from the base to the rim centre.
      bearing_range: Direction of the hoop from the base, in radians.
      height_range: Rim height above the floor.
      launch_angle: Launch angle of the baseline throw, in radians.
      speed_scale: Calibration gain on the baseline's release speed.
      approach_range: Angle the hoop is turned away from facing the robot, in
        radians. Zero is a straight-on shot; at 90 degrees the robot would be
        level with the backboard.
    """
    self._base_pos = base_pos
    self._distance_range = distance_range
    self._bearing_range = bearing_range
    self._height_range = height_range
    self._launch_angle = launch_angle
    # Calibration gain on the baseline's release speed.
    self._speed_scale = speed_scale
    self._approach_range = approach_range
    self._model = throw_model.ur5e_throw_model()

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    del config
    nworld, device = self._env.nworld, self._env.xpu_device

    def sample(low: float, high: float) -> torch.Tensor:
      return noise.sample_uniform((nworld,), device, low=low, high=high)

    distance = sample(*self._distance_range)
    bearing = sample(*self._bearing_range)
    height = sample(*self._height_range)
    base = torch.tensor(self._base_pos, device=device)
    hoop_pos = torch.stack(
        [
            base[0] + distance * torch.cos(bearing),
            base[1] + distance * torch.sin(bearing),
            height,
        ],
        dim=-1,
    )
    # The hoop faces the robot, turned by the approach angle of the shot.
    yaw = bearing + sample(*self._approach_range)
    zeros = torch.zeros_like(yaw)
    hoop_quat = torch.stack(
        [torch.cos(yaw / 2), zeros, zeros, torch.sin(yaw / 2)], dim=-1
    )
    hoop = self._env.device_layer.get_device("hoop")
    hoop.set_pos(env_mask, hoop_pos)
    hoop.set_quat(env_mask, hoop_quat)
    # The foot of the stand and the court follow the hoop along the floor.
    floor_pos = hoop_pos * torch.tensor([1.0, 1.0, 0.0], device=device)
    hoop_base = self._env.device_layer.get_device("hoop_base")
    hoop_base.set_pos(env_mask, floor_pos)
    hoop_base.set_quat(env_mask, hoop_quat)

    pan, release_vel, _ = self._model.plan(hoop_pos - base, self._launch_angle)
    release_vel = release_vel * self._speed_scale
    release_pose = torch.tensor(self._model.release_pose, device=device)
    throw = self._env.device_layer.get_device("throw")
    throw.set_plan(
        env_mask, pan, release_pose.expand(nworld, -1), release_vel
    )


def degrees(low: float, high: float) -> tuple[float, float]:
  return math.radians(low), math.radians(high)
