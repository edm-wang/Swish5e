"""Resetter for the shot task: place the hoop and plan the baseline throw."""

import math
from typing import Any

from reaf.simulation.torch import environment
from reaf.simulation.torch import noise
import torch

from swish5e import arena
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
      half_court: bool = False,
      min_distance: float = 1.0,
      drag: float = 0.0,
      wind_speed: float = 0.0,
      ball_weight_variation: float = 0.0,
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
      half_court: Stand the robot anywhere on the half court in front of the
        rim instead: uniform over the floor from the rim's level out to the
        halfway line and between the sidelines. Replaces `distance_range` and
        `approach_range`.
      min_distance: Closest the robot stands to the rim on the half court.
      drag: Air drag on the nominal ball, in 1/m. Zero is a vacuum.
      wind_speed: Each shot has a horizontal wind in a random direction with
        a speed up to this, in m/s. Needs `drag` to have any effect.
      ball_weight_variation: Each shot's ball weighs the nominal weight times
        a factor in [1 - x, 1 + x]. A lighter ball is slowed more by the air;
        the ball's size and its bounce are unchanged.
    """
    self._base_pos = base_pos
    self._distance_range = distance_range
    self._bearing_range = bearing_range
    self._height_range = height_range
    self._launch_angle = launch_angle
    # Calibration gain on the baseline's release speed.
    self._speed_scale = speed_scale
    self._approach_range = approach_range
    self._half_court = half_court
    self._min_distance = min_distance
    self._drag = drag
    self._wind_speed = wind_speed
    self._ball_weight_variation = ball_weight_variation
    self._model = throw_model.ur5e_throw_model()

  def on_reset(self, config: Any, env_mask: torch.Tensor) -> None:
    del config
    nworld, device = self._env.nworld, self._env.xpu_device

    def sample(low: float, high: float) -> torch.Tensor:
      return noise.sample_uniform((nworld,), device, low=low, high=high)

    if self._half_court:
      # The robot's spot in the hoop's frame: x out from the rim into the
      # court, y along the endline.
      out = sample(0.0, arena.HALF_LENGTH - arena.ENDLINE)
      across = sample(-arena.HALF_WIDTH, arena.HALF_WIDTH)
      distance = torch.hypot(out, across).clamp(min=self._min_distance)
      approach = torch.atan2(across, out)
    else:
      distance = sample(*self._distance_range)
      approach = sample(*self._approach_range)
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
    yaw = bearing + approach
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
    wind_speed = sample(0.0, self._wind_speed)
    wind_heading = sample(-math.pi, math.pi)
    wind = torch.stack(
        [
            wind_speed * torch.cos(wind_heading),
            wind_speed * torch.sin(wind_heading),
            torch.zeros_like(wind_speed),
        ],
        dim=-1,
    )
    weight = sample(
        1.0 - self._ball_weight_variation, 1.0 + self._ball_weight_variation
    )
    throw.set_air(env_mask, wind, self._drag / weight)
    throw.set_plan(
        env_mask, pan, release_pose.expand(nworld, -1), release_vel
    )


def degrees(low: float, high: float) -> tuple[float, float]:
  return math.radians(low), math.radians(high)
