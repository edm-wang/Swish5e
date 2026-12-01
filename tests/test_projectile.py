import math

import torch

from swish5e.baseline import projectile


def test_release_speed_lands_on_target():
  distance = torch.tensor([1.0, 2.0, 3.5])
  height = torch.tensor([-0.3, 0.2, 0.8])
  angle = math.radians(50.0)
  speed = projectile.release_speed(distance, height, angle)
  landed = projectile.landing_distance(speed, height, angle)
  assert torch.allclose(landed, distance, atol=1e-4)


def test_release_speed_is_nan_above_the_launch_line():
  speed = projectile.release_speed(
      torch.tensor([1.0]), torch.tensor([2.0]), math.radians(45.0)
  )
  assert torch.isnan(speed).all()
