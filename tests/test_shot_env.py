"""Runs the shot task on one plain-MuJoCo world (no GPU or Warp needed)."""

import pytest
from reaf.simulation.torch import flat_scene
import torch

from swish5e import objects
from swish5e.tasks.shot import task


@pytest.fixture(scope="module")
def env():
  cfg = task.ur5e_shot_env(speed_scale=1.0, gain_randomization=0.0)
  cfg.sim.nworld = 1
  cfg.sim.xpu_device = "cpu"
  cfg.sim.impl = "cpp"
  return flat_scene.build_env(cfg)


def _zero_action():
  return {"actions": torch.zeros(1, 4)}


def _run_until_done(env, max_steps=140):
  throw = env.device_layer.get_device("throw")
  for step in range(1, max_steps + 1):
    env.step(_zero_action())
    if bool(throw._done):
      return step
  raise AssertionError("the shot was never decided")


def test_observation_and_action_shapes(env):
  timestep = env.reset()
  assert timestep.observation["policy"].shape == (1, 21)
  assert timestep.observation["critic"].shape == (1, 30)
  assert env.action_spec()["actions"].shape == (1, 4)


def test_baseline_throw_releases_near_the_planned_speed(env):
  torch.manual_seed(0)
  env.reset()
  throw = env.device_layer.get_device("throw")
  steps = _run_until_done(env)
  assert steps * task.CONTROL_TIMESTEP < task.SHOT_TIMEOUT
  assert bool(throw._released)
  assert 3.0 < float(throw._release_speed) < 7.0
  # The baseline ignores actuator dynamics: it should be close, not perfect.
  assert float(throw._miss_dist) < 0.6


def test_ball_dropped_through_the_rim_scores(env):
  env.reset()
  throw = env.device_layer.get_device("throw")
  data = env.device_layer.sim.data
  release_step = round(throw.release_time / task.CONTROL_TIMESTEP) + 1
  for _ in range(release_step):
    env.step(_zero_action())
  assert bool(throw._released) and not bool(throw._decided)
  rim = data.mocap_pos[0, throw._mocap_id].clone()
  adr = throw._ball_qpos
  data.qpos[0, adr : adr + 3] = rim + torch.tensor([0.0, 0.0, 0.3])
  data.qvel[0, throw._ball_qvel : throw._ball_qvel + 6] = 0.0
  throw._prev_height[:] = rim[2] + 0.3
  _run_until_done(env)
  assert bool(throw._scored)
  assert float(throw._miss_dist) < objects.RIM_RADIUS - objects.BALL_RADIUS


def test_ball_dropped_beside_the_rim_misses(env):
  env.reset()
  throw = env.device_layer.get_device("throw")
  data = env.device_layer.sim.data
  release_step = round(throw.release_time / task.CONTROL_TIMESTEP) + 1
  for _ in range(release_step):
    env.step(_zero_action())
  rim = data.mocap_pos[0, throw._mocap_id].clone()
  adr = throw._ball_qpos
  data.qpos[0, adr : adr + 3] = rim + torch.tensor([0.0, 0.4, 0.3])
  data.qvel[0, throw._ball_qvel : throw._ball_qvel + 6] = 0.0
  throw._prev_height[:] = rim[2] + 0.3
  _run_until_done(env)
  assert not bool(throw._scored)
  assert float(throw._miss_dist) == pytest.approx(0.4, abs=0.02)


def test_angled_hoop_is_observed_and_turned():
  cfg = task.ur5e_shot_env(
      speed_scale=1.0, gain_randomization=0.0, approach_range=(40.0, 40.0)
  )
  cfg.sim.nworld = 1
  cfg.sim.xpu_device = "cpu"
  cfg.sim.impl = "cpp"
  angled = flat_scene.build_env(cfg)
  timestep = angled.reset()
  assert timestep.observation["policy"].shape == (1, 23)
  # The approach terms are the last two of the policy's observation.
  approach = timestep.observation["policy"][0, -2:]
  expected = torch.deg2rad(torch.tensor(40.0))
  assert torch.allclose(
      approach, torch.stack([expected.sin(), expected.cos()]), atol=1e-4
  )


def test_half_court_puts_the_robot_in_front_of_the_rim():
  cfg = task.ur5e_shot_env(gain_randomization=0.0, half_court=True)
  cfg.sim.nworld = 1
  cfg.sim.xpu_device = "cpu"
  cfg.sim.impl = "cpp"
  court = flat_scene.build_env(cfg)
  torch.manual_seed(0)
  for _ in range(20):
    observation = court.reset().observation["policy"][0]
    distance = float(torch.linalg.norm(observation[:2]))
    assert 1.0 - 1e-4 <= distance < 7.0
    # In front of the rim: within 90 degrees of straight on.
    assert float(observation[-1]) >= -1e-4


def test_air_slows_the_ball_and_is_observed():
  def landing(air):
    cfg = task.ur5e_shot_env(
        gain_randomization=0.0, distance_range=(3.0, 3.0), air=air
    )
    cfg.sim.nworld = 1
    cfg.sim.xpu_device = "cpu"
    cfg.sim.impl = "cpp"
    built = flat_scene.build_env(cfg)
    torch.manual_seed(0)
    observation = built.reset().observation["policy"]
    throw = built.device_layer.get_device("throw")
    _run_until_done(built)
    return observation, bool(throw._scored), float(throw._miss_dist)

  observation, scored, _ = landing(air=False)
  assert observation.shape == (1, 21) and scored
  observation, scored, miss = landing(air=True)
  assert observation.shape == (1, 25)
  # No wind, nominal ball: the last four terms are zero wind and unit drag.
  assert torch.allclose(observation[0, -4:], torch.tensor([0.0, 0.0, 0.0, 1.0]))
  assert not scored and miss > 0.05
