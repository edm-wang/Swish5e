"""UR5e basketball shot: one throw per episode at a randomly placed hoop."""

import math

import mujoco
from mujoco_playground._src.objects import primitive
from reaf.simulation import torch as device
from reaf.simulation.torch import action_history
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import processors

from swish5e import objects
from swish5e.robots.ur5e import constant
from swish5e.robots.ur5e import scene as ur5e_scene
from swish5e.tasks.shot import mdp
from swish5e.tasks.shot import reset
from swish5e.tasks.shot import throw_device

CONTROL_TIMESTEP = 0.02
SIMULATION_TIMESTEP = 0.002
# The arm waits, swings, and releases at HOLD_TIME + SWING_TIME.
HOLD_TIME = 0.2
SWING_TIME = 0.4
# A shot still undecided at SHOT_TIMEOUT counts as a miss.
SHOT_TIMEOUT = 2.4
EPISODE_LENGTH = 2.6
# Largest residual joint offset the policy can command, in radians.
RESIDUAL_SCALE = 0.3
LAUNCH_ANGLE = math.radians(50.0)


def _base_scene() -> mujoco.MjSpec:
  spec = primitive.plane()
  spec.stat.center = [1.0, 0.0, 0.8]
  spec.stat.extent = 2.5
  spec.visual.global_.azimuth = 120.0
  spec.visual.global_.elevation = -15.0
  x, y, z = constant.BASE_POS
  spec.worldbody.add_geom(
      name="pedestal",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.1, 0.1, z / 2],
      pos=[x, y, z / 2],
      rgba=[0.3, 0.3, 0.3, 1.0],
      contype=0,
      conaffinity=0,
  )
  return spec


def ur5e_shot_env() -> config.Environment:
  """UR5e shot environment configuration."""
  joints = [constant.PREFIX + j for j in constant.JOINTS]
  actuators = [constant.PREFIX + a for a in constant.ACTUATORS]
  num_active = constant.NUM_ACTIVE

  devices = {
      "arm": config.Component(
          device.ArticulatedDevice,
          joint_names=joints,
          measurements=["joint_pos", "joint_vel"],
      ).attach(ur5e_scene.ur5e, prefix="ur5e", pos=constant.BASE_POS),
      "ball": config.Component(
          device.FreeDevice,
          body_name="ball/ball",
          joint_name="ball/ball_freejoint",
          measurements=["xpos", "joint_vel"],
      ).attach(objects.ball, prefix="ball", pos=(0.0, 0.0, 2.0)),
      "hoop": config.Component(
          device.MocapDevice,
          body_name="hoop/hoop",
      ).attach(objects.hoop, prefix="hoop", pos=(2.0, 0.0, 1.2)),
      # Listed last so that it steps after the devices it reads from.
      "throw": config.Component(
          throw_device.ThrowDevice,
          joint_names=joints,
          actuator_names=actuators,
          num_active=num_active,
          wrist_hold=constant.WRIST_HOLD,
          ball_joint="ball/ball_freejoint",
          ball_radius=objects.BALL_RADIUS,
          cradle_site=constant.PREFIX + constant.CRADLE_SITE,
          hoop_body="hoop/hoop",
          rim_radius=objects.RIM_RADIUS,
          hold_time=HOLD_TIME,
          swing_time=SWING_TIME,
          timeout=SHOT_TIMEOUT,
      ),
  }

  policy_obs = {
      "hoop": config.Obs(
          mdp.obs_hoop, hoop_key="hoop/mocap_pos", base_pos=constant.BASE_POS
      ).configure(output_shape=(3,)),
      "joint_pos": config.Obs("arm/joint_pos").configure(output_shape=(6,)),
      "joint_vel": config.Obs("arm/joint_vel").configure(
          output_shape=(6,), scale=0.1
      ),
      "phase": config.Obs("throw/phase").configure(output_shape=(1,)),
      "released": config.Obs("throw/released").configure(output_shape=(1,)),
      "last_action": config.Obs("actions").configure(
          output_shape=(num_active,)
      ),
  }
  critic_obs = dict(policy_obs)
  critic_obs["ball_to_hoop"] = config.Obs(
      mdp.obs_relative, key="ball/xpos", hoop_key="hoop/mocap_pos"
  ).configure(output_shape=(3,))
  critic_obs["ball_vel"] = config.Obs("ball/joint_vel").configure(
      output_shape=(6,), scale=0.1
  )

  # Rewards are multiplied by the control timestep, so the two terminal terms
  # are weighted by its inverse: a make is worth 10, a miss costs its distance.
  per_step = 1.0 / CONTROL_TIMESTEP
  rewards = {
      "make": config.Reward(
          mdp.reward_make,
          done_key="throw/done",
          scored_key="throw/scored",
          weight=10.0 * per_step,
      ),
      "miss": config.Reward(
          mdp.reward_miss,
          done_key="throw/done",
          miss_key="throw/miss_dist",
          max_dist=3.0,
          weight=1.0 * per_step,
      ),
      "residual": config.Reward(
          mdp.reward_residual, residual_key="throw/residual", weight=0.1
      ),
  }
  metrics = {
      "make": config.Metric(
          mdp.metric_scalar, key="throw/scored", reduce="last"
      ),
      "miss_dist": config.Metric(
          mdp.metric_scalar, key="throw/miss_dist", reduce="last"
      ),
      "release_speed": config.Metric(
          mdp.metric_scalar, key="throw/release_speed", reduce="last"
      ),
  }

  task_layer = config.TaskLayer(
      command_feature_producers={
          "action_history": config.Component(
              action_history.ActionHistory,
              key="actions",
              history_length=1,
              feature_shape=(num_active,),
          ),
      },
      command_processors={
          "residual": config.Component(
              processors.TransformActions,
              output_key="throw/residual",
              scale=RESIDUAL_SCALE,
              clip=(-RESIDUAL_SCALE, RESIDUAL_SCALE),
          ),
      },
      rewards=rewards,
      metrics=metrics,
      terminations={
          "shot_decided": config.Term(
              mdp.terminate_when_done, done_key="throw/done"
          ),
      },
  )

  resetters = {
      "shot": config.Component(
          reset.ShotResetter,
          base_pos=constant.BASE_POS,
          distance_range=(1.5, 2.5),
          bearing_range=reset.degrees(-30.0, 30.0),
          height_range=(0.9, 1.5),
          launch_angle=LAUNCH_ANGLE,
      ),
  }

  return config.Environment(
      base_scene=_base_scene(),
      device_layer=config.DeviceLayer(devices=devices),
      task_layer=task_layer,
      observation_adapter={
          "policy": config.ObsGroup(terms=policy_obs),
          "critic": config.ObsGroup(terms=critic_obs),
      },
      resetters=resetters,
      nan_termination=True,
      sim=config.Sim(
          control_timestep=CONTROL_TIMESTEP,
          simulation_timestep=SIMULATION_TIMESTEP,
          nconmax=32,
          njmax=128,
      ),
      episode_length_secs=EPISODE_LENGTH,
  )
