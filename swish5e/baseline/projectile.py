"""Drag-free projectile motion: the physics baseline's only model."""

import math

import torch

GRAVITY = 9.81


def release_speed(
    distance: torch.Tensor, height: torch.Tensor, angle: float
) -> torch.Tensor:
  """Speed that carries a ball `distance` forward and `height` up.

  Args:
    distance: Horizontal distance from the release point to the target.
    height: Target height minus release height.
    angle: Launch angle above horizontal, in radians.

  Returns:
    The release speed. It is NaN where the target lies above the launch line
    (`height >= distance * tan(angle)`), which no speed can reach.
  """
  drop = distance * math.tan(angle) - height
  speed_sq = GRAVITY * distance**2 / (2.0 * math.cos(angle) ** 2 * drop)
  return torch.where(drop > 0, speed_sq, torch.nan).sqrt()


def landing_distance(
    speed: torch.Tensor, height: torch.Tensor, angle: float
) -> torch.Tensor:
  """Horizontal distance at which the ball comes down through `height`."""
  vx = speed * math.cos(angle)
  vz = speed * math.sin(angle)
  disc = vz**2 - 2.0 * GRAVITY * height
  t = (vz + torch.where(disc >= 0, disc, torch.nan).sqrt()) / GRAVITY
  return vx * t
