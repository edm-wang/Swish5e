"""Evaluates the physics baseline (zero residual) on the shot task.

  python scripts/eval_baseline.py --nworld=8 --device=cpu
"""

from absl import app
from absl import flags
from mujoco_playground._src.rl import env_registry
import torch

from swish5e.rl import registry

_NWORLD = flags.DEFINE_integer("nworld", 8, "Number of shots, one per world.")
_DEVICE = flags.DEFINE_string("device", "cpu", "Torch device, e.g. cpu or cuda:0.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed.")


def main(argv):
  del argv
  torch.manual_seed(_SEED.value)
  nworld = _NWORLD.value
  # One world runs on plain MuJoCo; more than one needs MuJoCo Warp.
  env = env_registry.get(registry.UR5E_SHOT).env_builder(
      nworld=nworld, device=_DEVICE.value, impl="cpp" if nworld == 1 else "warp"
  )
  layer = env.device_layer
  throw = layer.get_device("throw")
  spec = env.action_spec()["actions"]
  action = {"actions": torch.zeros(spec.shape, device=env.xpu_device)}

  env.reset()
  decided = torch.zeros(nworld, dtype=torch.bool, device=env.xpu_device)
  results = {
      key: torch.zeros(nworld, device=env.xpu_device)
      for key in ("scored", "miss_dist", "release_speed")
  }
  while not decided.all():
    env.step(action)
    measured = throw.get_measurements(layer.sim)
    new = (measured["throw/done"].squeeze(-1) > 0) & ~decided
    for key, value in results.items():
      value[new] = measured[f"throw/{key}"].squeeze(-1)[new].to(value.dtype)
    decided |= new

  print(f"shots:              {nworld}")
  print(f"make rate:          {100 * results['scored'].mean().item():.1f}%")
  print(f"mean miss distance: {results['miss_dist'].mean().item():.3f} m")
  print(f"mean release speed: {results['release_speed'].mean().item():.2f} m/s")


if __name__ == "__main__":
  app.run(main)
