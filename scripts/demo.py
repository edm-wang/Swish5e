"""Live demo: the robot shoots from random spots in an interactive viewer.

  # macOS (the viewer needs mjpython there); Linux can use python.
  .venv/bin/mjpython scripts/demo.py

Each shot is run twice under identical conditions (same spot, rim height,
wind, ball and motor gains): first the scripted physics baseline, then the
baseline with the trained residual policy. The terminal prints the conditions
and whether each one scored. Close the viewer window to stop.

  --shots=N        stop after N shots (default: run until the window closes)
  --speed=0.5      playback speed; 1.0 is real time
  --policy_only    skip the baseline run
  --headless       no viewer, just the printed results (for checking a setup)
"""

import dataclasses
import json
import time

from absl import app
from absl import flags
import mujoco
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
import numpy as np
from reaf.simulation import torch as reaf_torch
from rsl_rl import runners
import tensordict
import torch

from swish5e.rl import registry
from swish5e.robots.ur5e import constant

# The setting the shipped weights were trained on.
_HARD = (
    '{"half_court": true, "air": true, "wind_speed": 3.0,'
    ' "ball_weight_variation": 0.3, "residual_scale": 0.5}'
)
_CHECKPOINT = flags.DEFINE_string(
    "checkpoint", "checkpoints/dr20_hard.pt", "Trained policy weights."
)
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides", _HARD,
    "JSON dict of environment arguments; must match the checkpoint.",
)
_SHOTS = flags.DEFINE_integer("shots", 0, "Number of shots; 0 runs until closed.")
_SEED = flags.DEFINE_integer("seed", 0, "Seed of the first shot.")
_SPEED = flags.DEFINE_float("speed", 0.6, "Playback speed; 1.0 is real time.")
_POLICY_ONLY = flags.DEFINE_bool("policy_only", False, "Skip the baseline run.")
_HEADLESS = flags.DEFINE_bool("headless", False, "Run without the viewer.")
# Seconds the ball is followed after a shot is decided.
_FOLLOW_THROUGH = 0.6


def _aim(camera, hoop_pos: np.ndarray) -> None:
  """Frames the robot and the hoop from the side."""
  base = np.asarray(constant.BASE_POS)
  to_hoop = hoop_pos[:2] - base[:2]
  distance = float(np.linalg.norm(to_hoop))
  camera.lookat[:] = [*(base[:2] + 0.5 * to_hoop), 0.9]
  camera.distance = 2.5 + 1.1 * distance
  camera.azimuth = 70.0 + np.degrees(np.arctan2(to_hoop[1], to_hoop[0]))
  camera.elevation = -18.0


def main(argv):
  del argv
  entry = env_registry.get(registry.UR5E_SHOT)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = 1
  overrides = json.loads(_ENV_OVERRIDES.value)
  env = entry.env_builder(nworld=1, device="cpu", impl="cpp", **overrides)
  wrapped = vecenv_wrapper.RslRlVecEnvWrapper(
      env, cfg=agent_cfg.vecenv_wrapper_cfg
  )
  runner = runners.OnPolicyRunner(
      wrapped, dataclasses.asdict(agent_cfg), device="cpu"
  )
  runner.load(
      checkpoint_lib.read_checkpoint(_CHECKPOINT.value), map_location="cpu"
  )
  policy = runner.get_inference_policy(device="cpu")
  env.auto_reset_mode = reaf_torch.AutoResetMode.SYNC

  sim = env.device_layer.sim
  throw = env.device_layer.get_device("throw")
  model, data = sim.mj_model, sim.mj_data
  step_time = env.device_layer.control_timestep
  substeps = round(step_time / model.opt.timestep)

  viewer = None
  if not _HEADLESS.value:
    from mujoco import viewer as viewer_lib  # pylint: disable=g-import-not-at-top

    viewer = viewer_lib.launch_passive(
        model, data, show_left_ui=False, show_right_ui=False
    )

  def show() -> bool:
    """Draws the current state; returns False once the window is closed."""
    if viewer is None:
      return True
    if not viewer.is_running():
      return False
    mujoco.mj_forward(model, data)
    viewer.sync()
    time.sleep(step_time / _SPEED.value)
    return True

  def shoot(seed: int, use_policy: bool) -> bool | None:
    """Runs one shot; returns whether it scored, or None if the window closed."""
    torch.manual_seed(seed)
    timestep = env.reset()
    hoop = np.asarray(data.mocap_pos[throw._mocap_id])
    if viewer is not None:
      with viewer.lock():
        _aim(viewer.cam, hoop)
    if not use_policy or _POLICY_ONLY.value:
      to_hoop = hoop[:2] - np.asarray(constant.BASE_POS)[:2]
      wind = throw._wind[0].numpy()
      print(
          f"shot {seed}: {np.linalg.norm(to_hoop):.1f} m from the rim, rim at"
          f" {hoop[2]:.2f} m, wind {np.linalg.norm(wind):.1f} m/s"
      )
    while not bool(throw._done):
      if use_policy:
        actions = policy(
            tensordict.TensorDict(timestep.observation, batch_size=[1])
        )
      else:
        actions = torch.zeros((1, wrapped.num_actions))
      timestep = env.step(vecenv_wrapper.split_actions(actions, env.action_spec()))
      if not show():
        return None
    made = bool(throw._scored)
    for _ in range(round(_FOLLOW_THROUGH / step_time)):
      mujoco.mj_step(model, data, substeps)
      if not show():
        return None
    name = "residual policy" if use_policy else "physics baseline"
    print(f"  {name}: {'MAKE' if made else 'miss'}")
    return made

  tally = {"physics baseline": [0, 0], "residual policy": [0, 0]}
  shot = 0
  with torch.inference_mode():
    while _SHOTS.value == 0 or shot < _SHOTS.value:
      seed = _SEED.value + shot
      closed = False
      for use_policy in ((True,) if _POLICY_ONLY.value else (False, True)):
        made = shoot(seed, use_policy)
        if made is None:
          closed = True
          break
        name = "residual policy" if use_policy else "physics baseline"
        tally[name][0] += int(made)
        tally[name][1] += 1
      if closed:
        break
      shot += 1
  if viewer is not None:
    viewer.close()
  for name, (makes, total) in tally.items():
    if total:
      print(f"{name}: {makes}/{total}")


if __name__ == "__main__":
  app.run(main)
