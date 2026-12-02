"""Evaluates the baseline or a trained policy on the shot task.

Every world takes one shot at its own randomly placed hoop. With the same
`--seed` and `--nworld`, the baseline and a policy face the same hoops.

  python scripts/evaluate.py --nworld=1                       # baseline
  python scripts/evaluate.py --nworld=1024 --device=cuda:0 \
      --checkpoint=runs/ur5e_shot                             # trained policy
"""

import dataclasses
import json

from absl import app
from absl import flags
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
from reaf.simulation import torch as reaf_torch
from rsl_rl import runners
import numpy as np
import tensordict
import torch

from swish5e.rl import registry
from swish5e.robots.ur5e import constant

_NWORLD = flags.DEFINE_integer("nworld", 8, "Number of shots, one per world.")
_DEVICE = flags.DEFINE_string("device", "cpu", "Torch device, e.g. cpu or cuda:0.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed for hoop positions.")
_CHECKPOINT = flags.DEFINE_string(
    "checkpoint",
    None,
    "A model_*.pt file or a run directory. Omit to evaluate the baseline"
    " (zero residual).",
)
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides", None, "JSON dict of arguments for the environment config."
)
_OUTPUT = flags.DEFINE_string("output", None, "Write the results here as JSON.")
_SHOTS_OUTPUT = flags.DEFINE_string(
    "shots_output", None,
    "Write every shot's conditions and result here as an .npz file.",
)


def main(argv):
  del argv
  nworld, device = _NWORLD.value, _DEVICE.value
  entry = env_registry.get(registry.UR5E_SHOT)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = nworld
  overrides = json.loads(_ENV_OVERRIDES.value) if _ENV_OVERRIDES.value else {}
  # One world runs on plain MuJoCo; more than one needs MuJoCo Warp.
  overrides.setdefault("impl", "cpp" if nworld == 1 else "warp")

  torch.manual_seed(_SEED.value)
  env = entry.env_builder(nworld=nworld, device=device, **overrides)
  wrapped = vecenv_wrapper.RslRlVecEnvWrapper(
      env, cfg=agent_cfg.vecenv_wrapper_cfg
  )
  policy = None
  if _CHECKPOINT.value:
    runner = runners.OnPolicyRunner(
        wrapped, dataclasses.asdict(agent_cfg), device=device
    )
    runner.load(
        checkpoint_lib.read_checkpoint(_CHECKPOINT.value), map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  # Step the environment directly so that shot results can be read before the
  # finished worlds are reset.
  env.auto_reset_mode = reaf_torch.AutoResetMode.SYNC
  layer = env.device_layer
  throw = layer.get_device("throw")
  torch.manual_seed(_SEED.value)
  timestep = env.reset()
  # Each shot's conditions, read before any world is reset for its next shot.
  data = layer.sim.data
  hoop = data.mocap_pos[:, throw._mocap_id].clone()
  quat = data.mocap_quat[:, throw._mocap_id]
  yaw = 2.0 * torch.atan2(quat[:, 3], quat[:, 0])
  base = torch.as_tensor(constant.BASE_POS, device=hoop.device, dtype=hoop.dtype)
  offset = (base - hoop)[:, :2]
  conditions = {
      # The robot's spot in the court's frame (see arena.py): the court runs
      # along -x from the rim, and y is across it.
      "court_x": torch.cos(yaw) * offset[:, 0] + torch.sin(yaw) * offset[:, 1],
      "court_y": -torch.sin(yaw) * offset[:, 0] + torch.cos(yaw) * offset[:, 1],
      "rim_height": hoop[:, 2],
      "wind_x": throw._wind[:, 0].clone(),
      "wind_y": throw._wind[:, 1].clone(),
      "drag": throw._drag.clone(),
  }
  decided = torch.zeros(nworld, dtype=torch.bool, device=env.xpu_device)
  results = {
      key: torch.zeros(nworld, device=env.xpu_device)
      for key in ("scored", "miss_dist", "release_speed")
  }
  zeros = torch.zeros((nworld, wrapped.num_actions), device=env.xpu_device)
  with torch.inference_mode():
    while not decided.all():
      if policy is None:
        actions = zeros
      else:
        obs = tensordict.TensorDict(timestep.observation, batch_size=[nworld])
        actions = policy(obs)
      timestep = env.step(
          vecenv_wrapper.split_actions(actions, env.action_spec())
      )
      measured = throw.get_measurements(layer.sim)
      new = (measured["throw/done"].squeeze(-1) > 0) & ~decided
      for key, value in results.items():
        value[new] = measured[f"throw/{key}"].squeeze(-1)[new].to(value.dtype)
      decided |= new

  summary = {
      "controller": "policy" if policy is not None else "baseline",
      "checkpoint": _CHECKPOINT.value,
      "shots": nworld,
      "seed": _SEED.value,
      "make_rate": results["scored"].mean().item(),
      "mean_miss_dist_m": results["miss_dist"].mean().item(),
      "median_miss_dist_m": results["miss_dist"].median().item(),
      "mean_release_speed_mps": results["release_speed"].mean().item(),
  }
  print(f"controller:         {summary['controller']}")
  print(f"shots:              {nworld}")
  print(f"make rate:          {100 * summary['make_rate']:.1f}%")
  print(f"mean miss distance: {summary['mean_miss_dist_m']:.3f} m")
  print(f"mean release speed: {summary['mean_release_speed_mps']:.2f} m/s")
  if _SHOTS_OUTPUT.value:
    np.savez(
        _SHOTS_OUTPUT.value,
        **{k: v.cpu().numpy() for k, v in (conditions | results).items()},
    )
  if _OUTPUT.value:
    with open(_OUTPUT.value, "w") as f:
      json.dump(summary, f, indent=2)


if __name__ == "__main__":
  app.run(main)
