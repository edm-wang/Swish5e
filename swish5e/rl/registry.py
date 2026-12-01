"""Registers Swish5e environments with MuJoCo Playground's RL registry.

Import this module before looking up an environment by name.
"""

import dataclasses

from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import rsl_config

from swish5e.tasks.shot import task as shot_task

UR5E_SHOT = "UR5eShot"


@dataclasses.dataclass
class ShotRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
  """RSL-RL PPO settings for the shot task. Untuned starting values."""

  obs_groups: dict[str, list[str]] = dataclasses.field(
      default_factory=lambda: {"actor": ["policy"], "critic": ["critic"]}
  )
  nworld: int = 4096
  max_iterations: int = 500
  # One shot lasts at most 130 control steps.
  num_steps_per_env: int = 32
  save_interval: int = 50
  experiment_name: str = "ur5e_shot"

  def __post_init__(self):
    self.actor.hidden_dims = (256, 128, 64)
    self.actor.obs_normalization = True
    self.actor.distribution_cfg = rsl_config.RslRlDistributionCfg(init_std=0.5)
    self.critic.hidden_dims = (256, 128, 64)
    self.critic.obs_normalization = True


env_registry.register(
    UR5E_SHOT, ShotRunnerCfg(), env_cfg_fn=shot_task.ur5e_shot_env
)
