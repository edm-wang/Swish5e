"""The ball and the hoop."""

import math

import mujoco

from swish5e import arena

BALL_RADIUS = 0.04
BALL_MASS = 0.06
# Radius of the rim's centre line, and of the rim tube itself.
RIM_RADIUS = 0.11
RIM_TUBE_RADIUS = 0.008
_RIM_SEGMENTS = 16
# Backboard: distance of its front face behind the rim's far edge, half-width,
# and the heights of its bottom and top edges relative to the rim.
_BOARD_GAP = 0.04
_BOARD_HALF_WIDTH = 0.25
_BOARD_BOTTOM = -0.04
_BOARD_TOP = 0.32
_NET_STRANDS = 12
_NET_DROP = 0.14
_NET_BOTTOM_RADIUS = 0.065
# The post stands this far behind the rim centre, and is long enough to reach
# the floor from the highest rim.
POST_OFFSET = 0.6
_POST_LENGTH = 1.7
# The key: the painted lane on the floor in front of the hoop.
_KEY_LENGTH = 0.95
_KEY_HALF_WIDTH = 0.36
_ORANGE = [0.9, 0.2, 0.1, 1.0]
_STEEL = [0.20, 0.22, 0.26, 1.0]
_PAD = [0.14, 0.30, 0.55, 1.0]
_KEY_PAINT = [0.14, 0.30, 0.55, 1.0]
_LINE = [0.97, 0.97, 0.95, 1.0]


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
  the body should be yawed to face +x away from the robot. Only the rim and
  the backboard collide; the net, the markings and the post are visual.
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
        rgba=_ORANGE,
        contype=1,
        conaffinity=1,
    )
  body.add_geom(
      name="backboard",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.01, _BOARD_HALF_WIDTH, (_BOARD_TOP - _BOARD_BOTTOM) / 2],
      pos=[
          RIM_RADIUS + _BOARD_GAP + 0.01,
          0.0,
          (_BOARD_TOP + _BOARD_BOTTOM) / 2,
      ],
      rgba=[0.95, 0.95, 0.95, 1.0],
      contype=1,
      conaffinity=1,
  )
  _add_backboard_markings(body)
  _add_net(body)
  _add_post(body)
  return spec


def _add_backboard_markings(body) -> None:
  """A border, the shooter's square, and the bracket that holds the rim."""
  face = RIM_RADIUS + _BOARD_GAP
  lo, hi = face - 0.002, face
  w, bottom, top, t = _BOARD_HALF_WIDTH, _BOARD_BOTTOM, _BOARD_TOP, 0.012
  dark = [0.1, 0.1, 0.12, 1.0]
  arena.add_box(body, "border_top", [lo, -w, top - t], [hi, w, top], dark)
  arena.add_box(body, "border_bottom", [lo, -w, bottom], [hi, w, bottom + t], dark)
  arena.add_box(body, "border_left", [lo, w - t, bottom], [hi, w, top], dark)
  arena.add_box(body, "border_right", [lo, -w, bottom], [hi, -w + t, top], dark)
  sw, sb, st = 0.09, 0.02, 0.15
  arena.add_box(body, "square_top", [lo, -sw, st - t], [hi, sw, st], _ORANGE)
  arena.add_box(body, "square_bottom", [lo, -sw, sb], [hi, sw, sb + t], _ORANGE)
  arena.add_box(body, "square_left", [lo, sw - t, sb], [hi, sw, st], _ORANGE)
  arena.add_box(body, "square_right", [lo, -sw, sb], [hi, -sw + t, st], _ORANGE)
  arena.add_box(
      body, "bracket", [RIM_RADIUS, -0.03, -0.012], [face, 0.03, 0.0], _ORANGE
  )


def _add_net(body) -> None:
  """Strands in a diamond pattern, narrowing below the rim."""
  white = [0.96, 0.96, 0.96, 1.0]
  step = 2.0 * math.pi / _NET_STRANDS

  def point(angle: float, level: float) -> list[float]:
    radius = RIM_RADIUS + (_NET_BOTTOM_RADIUS - RIM_RADIUS) * level
    return [radius * math.cos(angle), radius * math.sin(angle), -_NET_DROP * level]

  def strand(name: str, start: list[float], end: list[float]) -> None:
    arena.add_visual(
        body,
        name=name,
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.002, 0.0, 0.0],
        fromto=start + end,
        rgba=white,
    )

  levels = 3
  for i in range(_NET_STRANDS):
    for level in range(levels):
      # Each row is offset by half a strand, so the two directions cross.
      a = (i + 0.5 * level) * step
      top, bottom = level / levels, (level + 1) / levels
      strand(f"net_a_{i}_{level}", point(a, top), point(a + step / 2, bottom))
      strand(f"net_b_{i}_{level}", point(a, top), point(a - step / 2, bottom))
    a = (i + 0.5 * levels) * step
    strand(f"net_hem_{i}", point(a, 1.0), point(a + step, 1.0))


def _add_post(body) -> None:
  """The post behind the backboard and the arm that carries the board."""
  back = RIM_RADIUS + _BOARD_GAP + 0.02
  arm_z = 0.10
  arena.add_box(
      body, "arm", [back, -0.03, arm_z - 0.03], [POST_OFFSET, 0.03, arm_z + 0.03],
      _STEEL,
  )
  arena.add_visual(
      body,
      name="brace",
      type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      size=[0.015, 0.0, 0.0],
      fromto=[back, 0.0, 0.26, POST_OFFSET, 0.0, arm_z - 0.3],
      rgba=_STEEL,
  )
  arena.add_box(
      body, "post", [POST_OFFSET - 0.04, -0.04, -_POST_LENGTH],
      [POST_OFFSET + 0.04, 0.04, arm_z + 0.06], _STEEL,
  )


def hoop_base() -> mujoco.MjSpec:
  """What stands on the floor under the hoop: mocap body `base`.

  The origin is on the floor below the rim centre, with the same yaw as the
  hoop. It carries the foot of the stand, the padding round the post, and the
  key painted in front of the hoop. All of it is visual.
  """
  spec = mujoco.MjSpec()
  spec.modelname = "hoop_base"
  body = spec.worldbody.add_body(name="base", mocap=True)
  x = POST_OFFSET
  arena.add_box(body, "foot", [x - 0.2, -0.3, 0.0], [x + 0.5, 0.3, 0.1], _STEEL)
  arena.add_box(
      body, "weight", [x + 0.15, -0.24, 0.1], [x + 0.45, 0.24, 0.22], _STEEL
  )
  arena.add_box(body, "pad", [x - 0.07, -0.07, 0.1], [x + 0.07, 0.07, 0.75], _PAD)

  # The key runs from under the backboard toward the shooter.
  end = RIM_RADIUS + _BOARD_GAP
  start = end - _KEY_LENGTH
  w, half, paint = _KEY_HALF_WIDTH, arena.LINE_WIDTH / 2, 0.006
  arena.add_box(body, "key", [start, -w, 0.0], [end, w, 0.004], _KEY_PAINT)
  arena.add_box(body, "key_left", [start, w - half, 0.0], [end, w + half, paint], _LINE)
  arena.add_box(body, "key_right", [start, -w - half, 0.0], [end, -w + half, paint], _LINE)
  arena.add_box(body, "key_end", [end - half, -w, 0.0], [end + half, w, paint], _LINE)
  arena.add_box(
      body, "free_throw_line", [start - half, -w, 0.0], [start + half, w, paint],
      _LINE,
  )
  arena.add_arc(
      body, "free_throw_circle", (start, 0.0), w, math.pi / 2, 3 * math.pi / 2,
      paint, _LINE, segments=16,
  )
  return spec
