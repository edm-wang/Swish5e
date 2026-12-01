"""MjSpec for the UR5e from MuJoCo Menagerie, with a ball cradle on the flange."""

import mujoco

from swish5e import paths
from swish5e.robots.ur5e import constant


def ur5e() -> mujoco.MjSpec:
  """Returns the Menagerie UR5e with a cradle site and no self-collision.

  Arm collisions are switched off: only the ball, hoop and floor collide, which
  keeps the contact count small. The ball can therefore pass through the arm.
  """
  if not paths.UR5E_XML.is_file():
    raise FileNotFoundError(
        f"{paths.UR5E_XML} not found. Run `git submodule update --init` first."
    )
  spec = mujoco.MjSpec.from_file(str(paths.UR5E_XML))

  # The scene has more joints than the arm, so the arm-only keyframe is dropped.
  for key in list(spec.keys):
    spec.delete(key)

  for body in spec.bodies:
    for i, geom in enumerate(body.geoms):
      if not geom.name:
        geom.name = f"{body.name}_geom_{i}"
      geom.contype = 0
      geom.conaffinity = 0

  # The flange face is 0.1 m along wrist_3's y axis (see `attachment_site`).
  flange = spec.body("wrist_3_link")
  flange.add_site(
      name=constant.CRADLE_SITE,
      pos=[0.0, 0.1 + constant.CRADLE_OFFSET, 0.0],
      size=[0.005, 0.005, 0.005],
  )
  flange.add_geom(
      name="cradle_cup",
      type=mujoco.mjtGeom.mjGEOM_CYLINDER,
      size=[0.03, 0.005, 0.0],
      pos=[0.0, 0.105, 0.0],
      quat=[0.7071068, 0.7071068, 0.0, 0.0],
      rgba=[0.1, 0.1, 0.1, 1.0],
      contype=0,
      conaffinity=0,
      mass=0.05,
  )
  return spec
