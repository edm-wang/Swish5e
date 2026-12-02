"""Renders many parallel worlds of the shot task as a grid of half courts.

  python scripts/render_training.py --rows=6 --cols=8 --output=training.mp4

Every world is drawn in its own court's frame and the courts are tiled, so
each tile shows the robot at a different spot, with a different rim height.
The camera starts on one court and pulls back until the whole grid is in
view. Actions are the scripted swing plus exploration noise of the size PPO
starts training with, or a trained policy if `--checkpoint` is given.
"""

import copy
import dataclasses
import json

from absl import app
from absl import flags
import imageio
import mujoco
from mujoco_playground._src.rl.rsl_rl import checkpoint as checkpoint_lib
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper
import numpy as np
from rsl_rl import runners
import tensordict
import torch

from swish5e import arena
from swish5e.rl import registry

_OUTPUT = flags.DEFINE_string("output", "training.mp4", "Output video path.")
_CHECKPOINT = flags.DEFINE_string(
    "checkpoint", None, "A model_*.pt file or run directory (optional)."
)
_ENV_OVERRIDES = flags.DEFINE_string(
    "env_overrides", '{"half_court": true}',
    "JSON dict of arguments for the environment config.",
)
_ROWS = flags.DEFINE_integer("rows", 6, "Rows of courts.")
_COLS = flags.DEFINE_integer("cols", 8, "Columns of courts.")
_SECONDS = flags.DEFINE_float("seconds", 16.0, "Length of the clip.")
_FPS = flags.DEFINE_integer("fps", 30, "Video frame rate; 50 is real time.")
_NOISE = flags.DEFINE_float("noise", 0.5, "Std of the exploration noise.")
_SEED = flags.DEFINE_integer("seed", 0, "Random seed.")
_WIDTH = flags.DEFINE_integer("width", 1920, "Width in pixels.")
_HEIGHT = flags.DEFINE_integer("height", 1080, "Height in pixels.")
_DEVICE = flags.DEFINE_string("device", "cpu", "Torch device.")

# Not drawn: the seating would hide the neighbouring courts.
_HIDDEN = ("tier", "seats", "wall")
_GROUND = [0.20, 0.21, 0.23, 1.0]
# Size of one tile: the court, its run-off and a gap.
_PITCH_X = arena.HALF_LENGTH + 2.2
_PITCH_Y = 2 * arena.HALF_WIDTH + 2.6
# Camera at the start and the end of the clip: (distance, elevation, azimuth).
_CAMERA_START = (4.5, -14.0, 150.0)
_CAMERA_END_ELEVATION = -38.0
_CAMERA_END_AZIMUTH = 115.0


def _yaw_matrix(quat: np.ndarray) -> np.ndarray:
  yaw = 2.0 * np.arctan2(quat[3], quat[0])
  c, s = np.cos(yaw), np.sin(yaw)
  return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ease(t: float) -> float:
  """Smooth 0 to 1 with zero slope at both ends."""
  return t * t * (3.0 - 2.0 * t)


def main(argv):
  del argv
  rows, cols = _ROWS.value, _COLS.value
  nworld, device = rows * cols, _DEVICE.value
  entry = env_registry.get(registry.UR5E_SHOT)
  agent_cfg = entry.runner_cfg
  agent_cfg.nworld = nworld
  overrides = json.loads(_ENV_OVERRIDES.value)
  overrides.setdefault("impl", "warp")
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

  sim = env.device_layer.sim
  # A private copy of the model for drawing, so that hiding geoms and
  # widening the view cannot touch the simulation.
  model = copy.copy(sim.mj_model)
  for i in range(model.ngeom):
    hidden = any(word in model.geom(i).name for word in _HIDDEN)
    # Each world's floor plane is replaced by one slab under the whole grid.
    if hidden or model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
      model.geom_rgba[i, 3] = 0.0
      model.geom_matid[i] = -1
  model.vis.map.zfar = 400.0 / model.stat.extent
  model.vis.quality.shadowsize = 4096
  data = mujoco.MjData(model)
  court = int(model.body_mocapid[model.body("hoop_base/base").id])

  renderer = mujoco.Renderer(
      model, height=_HEIGHT.value, width=_WIDTH.value,
      max_geom=nworld * (model.ngeom + 20) + 100,
  )
  scene = renderer.scene
  option = mujoco.MjvOption()
  perturb = mujoco.MjvPerturb()
  camera = mujoco.MjvCamera()
  # Tile centres, with the start court in the middle of the grid.
  tiles = np.array([
      [(r - (rows - 1) / 2) * _PITCH_X, (c - (cols - 1) / 2) * _PITCH_Y, 0.0]
      for r in range(rows) for c in range(cols)
  ])
  focus = (rows // 2) * cols + cols // 2
  court_centre = np.array([arena.HALF_LENGTH / 2 - arena.ENDLINE, 0.0, 0.0])
  # Far enough back to see the whole grid at the end.
  far = 0.56 * max(rows * _PITCH_X * 1.6, cols * _PITCH_Y) + 6.0
  qpos = sim.data.qpos
  mocap_pos, mocap_quat = sim.data.mocap_pos, sim.data.mocap_quat

  def frame(t: float) -> np.ndarray:
    states = (
        qpos.detach().cpu().numpy(),
        mocap_pos.detach().cpu().numpy(),
        mocap_quat.detach().cpu().numpy(),
    )
    robot_in_court = None
    for world in range(nworld):
      data.qpos[:] = states[0][world]
      data.mocap_pos[:] = states[1][world]
      data.mocap_quat[:] = states[2][world]
      mujoco.mj_forward(model, data)
      start = 0 if world == 0 else scene.ngeom
      if world == 0:
        renderer.update_scene(data, camera=camera, scene_option=option)
      else:
        mujoco.mjv_addGeoms(
            model, data, option, perturb, mujoco.mjtCatBit.mjCAT_ALL, scene
        )
      # Move this world's geoms into its court's frame, then onto its tile.
      turn = _yaw_matrix(states[2][world, court]).T
      origin = states[1][world, court]
      offset = tiles[world] - court_centre
      for geom in scene.geoms[start:scene.ngeom]:
        geom.pos[:] = turn @ (geom.pos - origin) + offset
        geom.mat[:] = turn @ geom.mat
      if world == focus:
        robot_in_court = turn @ (data.body("ur5e/base").xpos - origin) + offset
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
        np.array([500.0, 500.0, 0.05]), np.array([0.0, 0.0, -0.055]),
        np.eye(3).flatten(), np.array(_GROUND, dtype=np.float32),
    )
    scene.ngeom += 1
    # Pull back from the robot on the focus court to the centre of the grid.
    # This places the camera for the next frame.
    s = _ease(min(1.0, max(0.0, (t - 0.12) / 0.8)))
    near, elevation, azimuth = _CAMERA_START
    close = robot_in_court + np.array([0.0, 0.0, 0.7])
    camera.lookat[:] = (1 - s) * close + s * np.zeros(3)
    camera.distance = near * (far / near) ** s
    camera.elevation = (1 - s) * elevation + s * _CAMERA_END_ELEVATION
    camera.azimuth = (1 - s) * azimuth + s * _CAMERA_END_AZIMUTH
    return renderer.render()

  steps = round(_SECONDS.value * _FPS.value)
  timestep = env.reset()
  frames = []
  with torch.inference_mode():
    # The camera is set at the end of frame(), so draw one frame to place it.
    frame(0.0)
    for step in range(steps):
      frames.append(frame(step / max(1, steps - 1)))
      if policy is None:
        actions = _NOISE.value * torch.randn(
            (nworld, wrapped.num_actions), device=env.xpu_device
        )
        actions = actions.clamp(-1.0, 1.0)
      else:
        obs = tensordict.TensorDict(timestep.observation, batch_size=[nworld])
        actions = policy(obs)
      timestep = env.step(
          vecenv_wrapper.split_actions(actions, env.action_spec())
      )
  renderer.close()
  imageio.mimsave(_OUTPUT.value, frames, fps=_FPS.value, macro_block_size=1)
  print(f"wrote {_OUTPUT.value} ({len(frames)} frames, {nworld} worlds)")


if __name__ == "__main__":
  app.run(main)
