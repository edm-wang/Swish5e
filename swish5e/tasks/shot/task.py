"""UR5e basketball shot: one throw per episode at a randomly placed hoop."""

import math

import mujoco
from mujoco_playground._src.objects import primitive
from reaf.simulation import torch as device
from reaf.simulation.torch import action_history
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors

from swish5e import arena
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
# The uncalibrated baseline lands about 0.2 m short because the arm lags the
# nominal swing. This gain removes that error at nominal actuator gains (32/32
# makes in scripts/calibrate_baseline.py).
CALIBRATED_SPEED_SCALE = 1.04
# Air drag on the ball, in 1/m: half the air density (1.2 kg/m^3) times the
# drag coefficient of a sphere (0.47) times its frontal area, over its mass.
BALL_DRAG = (
    0.5 * 1.2 * 0.47 * math.pi * objects.BALL_RADIUS**2 / objects.BALL_MASS
)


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
  arena.dress(spec)
  return spec


def ur5e_shot_env(
    speed_scale: float = CALIBRATED_SPEED_SCALE,
    release_delay: float = 0.0,
    gain_randomization: float = 0.2,
    distance_range: tuple[float, float] = (1.5, 2.5),
    approach_range: tuple[float, float] | None = None,
    half_court: bool = False,
    air: bool = False,
    wind_speed: float = 0.0,
    ball_weight_variation: float = 0.0,
    residual_scale: float = RESIDUAL_SCALE,
) -> config.Environment:
  """UR5e shot environment configuration.

  Args:
    speed_scale: Gain on the baseline's release speed. 1.0 is the uncalibrated
      physics baseline; the default was fitted with nominal actuator gains.
    release_delay: Extra time before the scripted release, in seconds.
    gain_randomization: Each episode scales the arm's position and damping
      gains by independent factors in [1 - x, 1 + x]. The baseline plans with
      the nominal gains, so only the policy can react to the change.
    distance_range: Horizontal distance from the robot's base to the rim
      centre, in metres. At the scale of the mini hoop the free-throw line is
      2.03 m from the rim and the three-point line 3.24 m.
    approach_range: Angle the hoop is turned away from facing the robot, in
      degrees, for shots from the wing rather than straight on. When given,
      the policy also observes this angle, so pass (0, 0) rather than None to
      run a policy trained with it on straight-on shots.
    half_court: Stand the robot anywhere on the half court in front of the
      rim (1 m to about 7 m away, up to 90 degrees off straight on). Replaces
      the two ranges above unless `approach_range` is also given, which then
      sets fixed test conditions for a policy trained on the half court.
    air: Slow the ball with air drag, which the baseline's projectile model
      leaves out. With it on, the policy also observes the wind and the
      ball's drag, as if from a wind gauge and a scale.
    wind_speed: Each shot has a horizontal wind in a random direction, up to
      this speed in m/s. Needs `air`.
    ball_weight_variation: Each shot's ball weighs the nominal weight times a
      factor in [1 - x, 1 + x], which changes how much the air slows it.
      Needs `air`.
    residual_scale: Largest joint offset the policy can add to the scripted
      swing, in radians.

  Returns:
    The environment config.
  """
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
      # Visual only: the foot of the stand and the court around the hoop.
      "hoop_base": config.Component(
          device.MocapDevice,
          body_name="hoop_base/base",
      ).attach(objects.hoop_base, prefix="hoop_base", pos=(2.0, 0.0, 0.0)),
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
          release_delay=release_delay,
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
  if approach_range is not None or half_court:
    policy_obs["approach"] = config.Obs(
        mdp.obs_approach,
        hoop_key="hoop/mocap_pos",
        quat_key="hoop/mocap_quat",
        base_pos=constant.BASE_POS,
    ).configure(output_shape=(2,))
  if air:
    policy_obs["wind"] = config.Obs("throw/wind").configure(output_shape=(3,))
    policy_obs["drag"] = config.Obs("throw/drag").configure(
        output_shape=(1,), scale=1.0 / BALL_DRAG
    )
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
              scale=residual_scale,
              clip=(-residual_scale, residual_scale),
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
          distance_range=tuple(distance_range),
          bearing_range=reset.degrees(-30.0, 30.0),
          height_range=(0.9, 1.5),
          launch_angle=LAUNCH_ANGLE,
          speed_scale=speed_scale,
          approach_range=reset.degrees(*(approach_range or (0.0, 0.0))),
          half_court=half_court and approach_range is None,
          drag=BALL_DRAG if air else 0.0,
          wind_speed=wind_speed,
          ball_weight_variation=ball_weight_variation,
      ),
  }
  if gain_randomization > 0:
    gain_noise = noise.uniform(
        1.0 - gain_randomization, 1.0 + gain_randomization, op="scale"
    )
    resetters["domain_randomization"] = config.Component(
        device.DomainRandomizationResetter,
        terms={
            "actuator_gains": config.Term(
                model_randomization.randomize_actuator_gains,
                pattern=constant.PREFIX + ".*",
                kp_noise=gain_noise,
                kd_noise=gain_noise,
                trigger="reset",
            ),
        },
    )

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
