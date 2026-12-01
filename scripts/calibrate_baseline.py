"""Sweeps the baseline's two calibration knobs on single-world shots.

  python scripts/calibrate_baseline.py --shots=16

Prints make count, mean signed miss along the throw direction (negative is
short), and mean miss distance for each (release_delay, speed_scale) pair. The
same hoops are used for every pair.
"""

from absl import app
from absl import flags
from reaf.simulation.torch import flat_scene
import torch

from swish5e.tasks.shot import task

_SHOTS = flags.DEFINE_integer("shots", 16, "Shots per setting.")
_SEED = flags.DEFINE_integer("seed", 1, "Random seed for hoop positions.")
_DELAYS = flags.DEFINE_list("delays", ["0.0", "0.01", "0.02"], "Release delays (s).")
_SCALES = flags.DEFINE_list("scales", ["1.0", "1.03", "1.06"], "Speed gains.")


def evaluate(delay: float, scale: float, shots: int, seed: int):
  """Returns (makes, mean along-track miss, mean miss distance)."""
  torch.manual_seed(seed)
  cfg = task.ur5e_shot_env(speed_scale=1.0, gain_randomization=0.0)
  cfg.sim.nworld = 1
  cfg.sim.xpu_device = "cpu"
  cfg.sim.impl = "cpp"
  cfg.device_layer.devices["throw"].runtime_params["release_delay"] = delay
  cfg.resetters["shot"].runtime_params["speed_scale"] = scale
  env = flat_scene.build_env(cfg)
  layer = env.device_layer
  throw = layer.get_device("throw")
  data = layer.sim.data
  action = {"actions": torch.zeros(1, 4)}
  ball = slice(throw._ball_qpos, throw._ball_qpos + 2)

  makes, along, miss = 0, 0.0, 0.0
  for _ in range(shots):
    env.reset()
    rim = data.mocap_pos[0, throw._mocap_id, :2].clone()
    start = None
    while not bool(throw._done):
      env.step(action)
      if start is None and bool(throw._released):
        start = data.qpos[0, ball].clone()
    direction = (rim - start) / torch.linalg.norm(rim - start)
    along += float((data.qpos[0, ball] - rim) @ direction)
    makes += int(bool(throw._scored))
    miss += float(throw._miss_dist)
  return makes, along / shots, miss / shots


def main(argv):
  del argv
  shots = _SHOTS.value
  for delay in map(float, _DELAYS.value):
    for scale in map(float, _SCALES.value):
      makes, along, miss = evaluate(delay, scale, shots, _SEED.value)
      print(
          f"delay {delay:.3f} s  scale {scale:.2f}:  makes {makes}/{shots}"
          f"  along {along:+.3f} m  miss {miss:.3f} m"
      )


if __name__ == "__main__":
  app.run(main)
