"""Observations, rewards, metrics and terminations for the shot task."""

from collections.abc import Mapping
from collections.abc import Sequence

from reaf.simulation.torch import functional_termination
import torch

Features = Mapping[str, torch.Tensor]
_TerminationResult = functional_termination.TerminationResult


def obs_hoop(
    features: Features, hoop_key: str, base_pos: Sequence[float]
) -> torch.Tensor:
  """Rim centre relative to the robot base."""
  hoop = features[hoop_key]
  return hoop - torch.as_tensor(base_pos, dtype=hoop.dtype, device=hoop.device)


def obs_approach(
    features: Features, hoop_key: str, quat_key: str, base_pos: Sequence[float]
) -> torch.Tensor:
  """Sine and cosine of the angle the hoop is turned from facing the robot."""
  hoop, quat = features[hoop_key], features[quat_key]
  base = torch.as_tensor(base_pos, dtype=hoop.dtype, device=hoop.device)
  offset = hoop - base
  bearing = torch.atan2(offset[..., 1], offset[..., 0])
  yaw = 2.0 * torch.atan2(quat[..., 3], quat[..., 0])
  approach = yaw - bearing
  return torch.stack([torch.sin(approach), torch.cos(approach)], dim=-1)


def obs_relative(
    features: Features, key: str, hoop_key: str
) -> torch.Tensor:
  """A position relative to the rim centre."""
  return features[key] - features[hoop_key]


def reward_make(features: Features, done_key: str, scored_key: str) -> torch.Tensor:
  """1 on the step a shot goes in."""
  return (features[done_key] * features[scored_key]).squeeze(-1)


def reward_miss(
    features: Features, done_key: str, miss_key: str, max_dist: float
) -> torch.Tensor:
  """Minus the miss distance, on the step the shot is decided."""
  miss = features[miss_key].clamp(max=max_dist)
  return -(features[done_key] * miss).squeeze(-1)


def reward_residual(features: Features, residual_key: str) -> torch.Tensor:
  """Penalty on the size of the residual command."""
  return -torch.sum(torch.square(features[residual_key]), dim=-1)


def metric_scalar(features: Features, key: str) -> torch.Tensor:
  return features[key].squeeze(-1)


def terminate_when_done(features: Features, done_key: str) -> torch.Tensor:
  """Ends the episode once the shot is decided."""
  done = features[done_key].squeeze(-1) > 0
  return torch.where(
      done,
      int(_TerminationResult.TERMINATE),
      int(_TerminationResult.DO_NOT_TERMINATE),
  )
