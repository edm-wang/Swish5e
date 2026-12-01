"""The ball and the hoop."""

import math

import mujoco

BALL_RADIUS = 0.04
BALL_MASS = 0.06
# Radius of the rim's centre line, and of the rim tube itself.
RIM_RADIUS = 0.11
RIM_TUBE_RADIUS = 0.008
_RIM_SEGMENTS = 16


def ball() -> mujoco.MjSpec:
  """A free mini basketball: body `ball`, joint `ball_freejoint`."""
  spec = mujoco.MjSpec()
  spec.modelname = "ball"
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_freejoint")
  body.add_geom(
      name="ball",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[BALL_RADIUS, 0.0, 0.0],
      mass=BALL_MASS,
      rgba=[0.9, 0.45, 0.1, 1.0],
      contype=1,
      conaffinity=1,
  )
  return spec


def hoop() -> mujoco.MjSpec:
  """A mocap hoop: body `hoop`, origin at the rim centre.

  The rim lies in the body's xy plane and the backboard is on its +x side, so
  the body should be yawed to face +x away from the robot.
  """
  spec = mujoco.MjSpec()
  spec.modelname = "hoop"
  body = spec.worldbody.add_body(name="hoop", mocap=True)
  for i in range(_RIM_SEGMENTS):
    a0 = 2.0 * math.pi * i / _RIM_SEGMENTS
    a1 = 2.0 * math.pi * (i + 1) / _RIM_SEGMENTS
    body.add_geom(
        name=f"rim_{i}",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[RIM_TUBE_RADIUS, 0.0, 0.0],
        fromto=[
            RIM_RADIUS * math.cos(a0),
            RIM_RADIUS * math.sin(a0),
            0.0,
            RIM_RADIUS * math.cos(a1),
            RIM_RADIUS * math.sin(a1),
            0.0,
        ],
        rgba=[0.9, 0.2, 0.1, 1.0],
        contype=1,
        conaffinity=1,
    )
  body.add_geom(
      name="backboard",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.01, 0.25, 0.18],
      pos=[RIM_RADIUS + 0.05, 0.0, 0.14],
      rgba=[0.95, 0.95, 0.95, 1.0],
      contype=1,
      conaffinity=1,
  )
  return spec
