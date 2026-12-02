"""Renders shots to an mp4: the baseline, a policy, or both side by side.

Each clip shows `--shots` consecutive throws, from the side looking down
(`--view=side`) or from behind the hoop at rim height (`--view=rim`). With
`--checkpoint`, the baseline (left) and the policy (right) throw at the same
hoops.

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
from swish5e.robots.ur5e import constant

_CHECKPOINT = flags.DEFINE_string(
    "checkpoint", None, "A model_*.pt file or run directory (optional)."
)
_OUTPUT = flags.DEFINE_string("output", "shot.mp4", "Output video path.")
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides", None, "JSON dict of arguments for the environment config."
)
_VIEW = flags.DEFINE_enum(
    "view", "side", ["side", "rim"],
    "Camera: from the side looking down, or from behind the hoop at rim height.",
)
_SHOTS = flags.DEFINE_integer("shots", 4, "Number of throws in the clip.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed for hoop positions.")
_FPS = flags.DEFINE_integer("fps", 25, "Video frame rate; 50 is real time.")
_WIDTH = flags.DEFINE_integer("width", 960, "Width of one panel in pixels.")
_HEIGHT = flags.DEFINE_integer("height", 540, "Height in pixels.")
# Seconds of flight shown after a shot is decided, so a make is seen to drop.
_FOLLOW_THROUGH = 0.5
# Camera views, chosen with --view.
#
# "side": from the side of the shot, looking 55 degrees down. The camera backs
# off only as far as the shot's length needs, so the arm, the ball's flight
# and the rim fill the frame at every distance.
_SIDE_ELEVATION = -55.0
_SIDE_LOOK_HEIGHT = 0.95
_SIDE_NEAR = 2.1  # Camera distance, plus _SIDE_PER_METRE per metre of shot.
_SIDE_PER_METRE = 0.9
# Seen from above, the floor faces the headlight and washes out.
_SIDE_LIGHT = 0.3
# "rim": from just behind the hoop, barely above the rim, looking at the
# robot. Metres beyond the rim centre on the robot's line of fire, to the side
# of that line, and above the rim.
_RIM_BEHIND = 1.2
_RIM_SIDE = 0.5
_RIM_ABOVE = 0.10
# Height above the robot's base that the rim view aims at.
_RIM_TARGET_HEIGHT = 0.45


def _aim(
    camera: mujoco.MjvCamera,
    view: str,
    hoop_pos: np.ndarray,
    hoop_yaw: float,
    base_pos: np.ndarray,
) -> None:
  """Places the camera for one shot; see the view constants above."""
  hoop_pos, base_pos = np.asarray(hoop_pos), np.asarray(base_pos)
  to_hoop = hoop_pos[:2] - base_pos[:2]
  if view == "side":
    distance = float(np.linalg.norm(to_hoop))
    camera.lookat[:] = [*(base_pos[:2] + 0.5 * to_hoop), _SIDE_LOOK_HEIGHT]
    camera.distance = _SIDE_NEAR + _SIDE_PER_METRE * distance
    camera.azimuth = 90.0 + np.degrees(np.arctan2(to_hoop[1], to_hoop[0]))
    camera.elevation = _SIDE_ELEVATION
    return
  # Stand behind the rim on the robot's line of fire, a step to one side. When
  # the robot shoots from an angle the backboard and the post swing to one
  # side of that line; stand on the other, so that they do not hide the robot.
  shot_yaw = np.arctan2(to_hoop[1], to_hoop[0])
  behind = np.array([np.cos(shot_yaw), np.sin(shot_yaw)])
  left = np.array([-behind[1], behind[0]])
  board_swings_left = np.sin(hoop_yaw - shot_yaw) > 0
  side = -_RIM_SIDE if board_swings_left else _RIM_SIDE
  position = np.array([
      *(hoop_pos[:2] + _RIM_BEHIND * behind + side * left),
      hoop_pos[2] + _RIM_ABOVE,
  ])
  target = base_pos + np.array([0.0, 0.0, _RIM_TARGET_HEIGHT])
  ray = target - position
  camera.lookat[:] = target
  camera.distance = float(np.linalg.norm(ray))
  camera.azimuth = float(np.degrees(np.arctan2(ray[1], ray[0])))
  camera.elevation = float(np.degrees(np.arcsin(ray[2] / camera.distance)))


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
  if _VIEW.value == "side":
    model.vis.headlight.diffuse[:] = _SIDE_LIGHT
    model.vis.headlight.ambient[:] = _SIDE_LIGHT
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
          _VIEW.value,
          data.mocap_pos[throw._mocap_id],
          2.0 * np.arctan2(quat[3], quat[0]),
          constant.BASE_POS,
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
