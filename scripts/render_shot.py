"""Renders shots to an mp4: the baseline, a policy, or both side by side.

Each clip shows `--shots` consecutive throws. With `--checkpoint`, the baseline
(left) and the policy (right) throw at the same hoops.

  python scripts/render_shot.py --output=baseline.mp4
  python scripts/render_shot.py --checkpoint=runs/ur5e_shot --output=compare.mp4
"""

import dataclasses
import json

from absl import app
from absl import flags
import imageio
import mujoco
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
from reaf.simulation import torch as reaf_torch
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
from rsl_rl import runners
import tensordict
import torch

from swish5e.rl import registry

_CHECKPOINT = flags.DEFINE_string(
    "checkpoint", None, "A model_*.pt file or run directory (optional)."
)
_OUTPUT = flags.DEFINE_string("output", "shot.mp4", "Output video path.")
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides", None, "JSON dict of arguments for the environment config."
)
_SHOTS = flags.DEFINE_integer("shots", 4, "Number of throws in the clip.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed for hoop positions.")
_FPS = flags.DEFINE_integer("fps", 25, "Video frame rate; 50 is real time.")
_WIDTH = flags.DEFINE_integer("width", 960, "Width of one panel in pixels.")
_HEIGHT = flags.DEFINE_integer("height", 540, "Height in pixels.")
# Seconds of flight shown after a shot is decided, so a make is seen to drop.
_FOLLOW_THROUGH = 0.5


def _aim(camera: mujoco.MjvCamera, hoop_pos: np.ndarray, yaw: float) -> None:
  """Points the camera at the same part of the court, wherever the hoop is.

  The court moves with the hoop from shot to shot. A camera fixed to the court
  shows the robot shooting from a different spot each time.
  """
  # Look down on the court in front of the hoop, from the side and a little
  # behind the shooter, so the lines fill the frame.
  forward, up = -1.5, 0.9
  camera.lookat[:] = [
      hoop_pos[0] + forward * np.cos(yaw),
      hoop_pos[1] + forward * np.sin(yaw),
      up,
  ]
  camera.distance = 5.2
  camera.azimuth = 62.0 + np.degrees(yaw)
  camera.elevation = -30.0


def _label(frame: np.ndarray, name: str, made: bool) -> np.ndarray:
  """Adds the controller name and the outcome, on a green or red strip."""
  image = Image.fromarray(frame)
  draw = ImageDraw.Draw(image)
  draw.rectangle(
      [0, 0, image.width, 34], fill=(40, 160, 70) if made else (200, 60, 50)
  )
  text = f"{name}: {'make' if made else 'miss'}"
  draw.text((12, 6), text, fill=(255, 255, 255), font=ImageFont.load_default(20))
  return np.asarray(image)


def render(
    checkpoint: str | None,
) -> tuple[list[list[np.ndarray]], list[bool]]:
  """Rolls out `--shots` throws; returns each shot's frames and its outcome."""
  entry = env_registry.get(registry.UR5E_SHOT)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = 1
  torch.manual_seed(_SEED.value)
  overrides = json.loads(_ENV_OVERRIDES.value) if _ENV_OVERRIDES.value else {}
  env = entry.env_builder(nworld=1, device="cpu", impl="cpp", **overrides)
  wrapped = vecenv_wrapper.RslRlVecEnvWrapper(
      env, cfg=agent_cfg.vecenv_wrapper_cfg
  )
  policy = None
  if checkpoint:
    runner = runners.OnPolicyRunner(
        wrapped, dataclasses.asdict(agent_cfg), device="cpu"
    )
    runner.load(checkpoint_lib.read_checkpoint(checkpoint), map_location="cpu")
    policy = runner.get_inference_policy(device="cpu")
  env.auto_reset_mode = reaf_torch.AutoResetMode.SYNC

  sim = env.device_layer.sim
  throw = env.device_layer.get_device("throw")
  model, data = sim.mj_model, sim.mj_data
  renderer = mujoco.Renderer(model, height=_HEIGHT.value, width=_WIDTH.value)
  camera = mujoco.MjvCamera()
  substeps = round(env.device_layer.control_timestep / model.opt.timestep)

  def frame() -> np.ndarray:
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    return renderer.render()

  frames, outcomes = [], []
  torch.manual_seed(_SEED.value)
  with torch.inference_mode():
    for _ in range(_SHOTS.value):
      timestep = env.reset()
      quat = data.mocap_quat[throw._mocap_id]
      _aim(
          camera,
          data.mocap_pos[throw._mocap_id],
          2.0 * np.arctan2(quat[3], quat[0]),
      )
      shot = [frame()]
      while not bool(throw._done):
        if policy is None:
          actions = torch.zeros((1, wrapped.num_actions))
        else:
          actions = policy(
              tensordict.TensorDict(timestep.observation, batch_size=[1])
          )
        timestep = env.step(
            vecenv_wrapper.split_actions(actions, env.action_spec())
        )
        shot.append(frame())
      made = bool(throw._scored)
      # Let the physics run on with the arm's last command.
      for _ in range(round(_FOLLOW_THROUGH / env.device_layer.control_timestep)):
        mujoco.mj_step(model, data, substeps)
        shot.append(frame())
      name = "Residual PPO" if policy is not None else "Physics baseline"
      frames.append([_label(f, name, made) for f in shot])
      outcomes.append(made)
  renderer.close()
  return frames, outcomes


def main(argv):
  del argv
  shots, outcomes = render(None)
  print(f"baseline makes: {sum(outcomes)}/{len(outcomes)}")
  if _CHECKPOINT.value:
    policy_shots, policy_outcomes = render(_CHECKPOINT.value)
    print(f"policy makes:   {sum(policy_outcomes)}/{len(policy_outcomes)}")
    for left, right in zip(shots, policy_shots):
      # The two throws can differ in length; hold the shorter one's last frame.
      length = max(len(left), len(right))
      left += [left[-1]] * (length - len(left))
      right += [right[-1]] * (length - len(right))
      left[:] = [np.hstack(pair) for pair in zip(left, right)]
  frames = [frame for shot in shots for frame in shot]
  imageio.mimsave(_OUTPUT.value, frames, fps=_FPS.value, macro_block_size=1)
  print(f"wrote {_OUTPUT.value} ({len(frames)} frames)")


if __name__ == "__main__":
  app.run(main)
