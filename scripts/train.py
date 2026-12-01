"""Trains a residual PPO policy on a Swish5e environment with RSL-RL.

This is MuJoCo Playground's RSL-RL training entry point with the Swish5e
environments registered, so it takes the same flags, for example:

  python scripts/train.py --logdir=runs/ur5e_shot
  python scripts/train.py --device=cpu \
      --overrides='{"nworld": 8, "max_iterations": 2}'
"""

from absl import app
from absl import flags
from mujoco_playground.rl.rsl_rl import train

from swish5e.rl import registry

if __name__ == "__main__":
  flags.FLAGS.set_default("env", registry.UR5E_SHOT)
  flags.FLAGS.set_default("logdir", "runs/ur5e_shot")
  app.run(train.main)
