"""Visual dressing for the scene: a half court, boards and seating.

Nothing here collides, so it does not change the physics.

The court is laid out around the hoop, as on a real court, at the scale of the
mini hoop. In this task the robot stays put and the hoop is placed at a new
spot for each shot, so the whole court is carried by the mocap body under the
hoop (`objects.hoop_base`). Seen from the court, it is the robot that stands
at a different distance each time.
"""

import math

import mujoco

# The rim is 0.11 m in radius against a real 0.2286 m.
SCALE = 0.48
# FIBA dimensions in metres, scaled. Distances along the court are measured
# from the rim centre unless noted.
ENDLINE = 1.575 * SCALE  # Behind the rim centre.
HALF_WIDTH = 7.5 * SCALE
HALF_LENGTH = 14.0 * SCALE  # Endline to halfway line.
KEY_HALF_WIDTH = 2.45 * SCALE
FREE_THROW_DISTANCE = (5.8 - 1.575) * SCALE
CIRCLE_RADIUS = 1.8 * SCALE
NO_CHARGE_RADIUS = 1.25 * SCALE
THREE_POINT_DISTANCE = 6.75 * SCALE
THREE_POINT_CORNER = HALF_WIDTH - 0.9 * SCALE  # Corner line, from the centre.
LINE_WIDTH = 0.03
_RUN_OFF = 1.0

_WOOD = [0.80, 0.62, 0.40, 1.0]
_WOOD_DARK = [0.77, 0.59, 0.375, 1.0]
_SURROUND = [0.20, 0.21, 0.23, 1.0]
_LINE = [0.97, 0.97, 0.95, 1.0]
_KEY_PAINT = [0.14, 0.30, 0.55, 1.0]
_BOARD = [0.16, 0.17, 0.18, 1.0]
_BOARD_TRIM = [0.42, 0.43, 0.45, 1.0]
_TIER = [0.15, 0.155, 0.165, 1.0]
_SEATS = ([0.27, 0.28, 0.30, 1.0], [0.32, 0.33, 0.35, 1.0])
_WALL = [0.07, 0.075, 0.085, 1.0]


def add_visual(body, **kwargs):
  """Adds a geom that takes no part in collisions."""
  return body.add_geom(contype=0, conaffinity=0, **kwargs)


def add_box(body, name, lo, hi, rgba, **kwargs):
  """Adds a non-colliding box spanning the corners `lo` and `hi`."""
  return add_visual(
      body,
      name=name,
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[(h - l) / 2 for l, h in zip(lo, hi)],
      pos=[(h + l) / 2 for l, h in zip(lo, hi)],
      rgba=rgba,
      **kwargs,
  )


def _add_arc(body, name, centre, radius, start, end, z, segments):
  """Adds a painted arc on the floor from angle `start` to `end` (radians)."""
  step = (end - start) / segments
  for i in range(segments):
    angle = start + (i + 0.5) * step
    add_visual(
        body,
        name=f"{name}_{i}",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        # Slightly long so that neighbouring segments overlap.
        size=[LINE_WIDTH / 2, radius * abs(step) * 0.55, z / 2],
        pos=[
            centre[0] + radius * math.cos(angle),
            centre[1] + radius * math.sin(angle),
            z / 2,
        ],
        quat=[math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)],
        rgba=_LINE,
    )


def _add_seating(body, name, lo, hi, axis, tiers=5):
  """Stepped seating rising along +`axis` from the box footprint `lo`-`hi`."""
  depth, rise = 0.55, 0.38
  for k in range(tiers):
    tier_lo, tier_hi = list(lo), list(hi)
    tier_lo[axis] = lo[axis] + depth * k
    tier_hi[axis] = tier_lo[axis] + depth
    top = 0.45 + rise * k
    tier_lo[2], tier_hi[2] = 0.0, top
    add_box(body, f"{name}_tier_{k}", tier_lo, tier_hi, _TIER)
    # A row of seats on each step, set back from its front edge.
    seat_lo, seat_hi = list(tier_lo), list(tier_hi)
    seat_lo[axis] += 0.15
    seat_lo[2], seat_hi[2] = top, top + 0.16
    add_box(body, f"{name}_seats_{k}", seat_lo, seat_hi, _SEATS[k % 2])


def add_court(spec: mujoco.MjSpec, body) -> None:
  """Adds a half court to `body`, whose origin is on the floor under the rim.

  The body's +x axis points from the shooter toward the backboard.
  """
  spec.add_texture(
      name="court_wood",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      rgb1=_WOOD[:3],
      rgb2=_WOOD_DARK[:3],
      width=256,
      height=256,
  )
  wood = spec.add_material(name="court_wood", texrepeat=[3, 26], reflectance=0.12)
  wood.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "court_wood"

  end = ENDLINE
  half = end - HALF_LENGTH  # x of the halfway line.
  far = half - CIRCLE_RADIUS - 0.4  # The wood runs a little into the other half.
  w, t = HALF_WIDTH, LINE_WIDTH / 2
  # Layers above the floor plane: wood, then the key's paint, then lines.
  wood_z, fill_z, line_z = 0.002, 0.004, 0.006
  add_box(
      body, "court", [far, -w - _RUN_OFF, 0.0], [end + _RUN_OFF, w + _RUN_OFF, wood_z],
      [1, 1, 1, 1], material="court_wood",
  )

  def line(name, x0, y0, x1, y1):
    add_box(body, name, [min(x0, x1) - t, min(y0, y1) - t, 0.0],
            [max(x0, x1) + t, max(y0, y1) + t, line_z], _LINE)

  line("endline", end, -w, end, w)
  line("halfway", half, -w, half, w)
  line("sideline_right", far, -w, end, -w)
  line("sideline_left", far, w, end, w)
  _add_arc(body, "centre_circle", (half, 0.0), CIRCLE_RADIUS, 0.0, 2 * math.pi,
           line_z, segments=48)

  key, ft = KEY_HALF_WIDTH, -FREE_THROW_DISTANCE
  add_box(body, "key", [ft, -key, 0.0], [end, key, fill_z], _KEY_PAINT)
  line("key_right", ft, -key, end, -key)
  line("key_left", ft, key, end, key)
  line("free_throw_line", ft, -key, ft, key)
  _add_arc(body, "free_throw_circle", (ft, 0.0), CIRCLE_RADIUS, math.pi / 2,
           3 * math.pi / 2, line_z, segments=32)
  _add_arc(body, "no_charge", (0.0, 0.0), NO_CHARGE_RADIUS, math.pi / 2,
           3 * math.pi / 2, line_z, segments=24)

  # Three-point line: an arc that meets a straight line in each corner.
  corner = THREE_POINT_CORNER
  sweep = math.asin(corner / THREE_POINT_DISTANCE)
  meet = -THREE_POINT_DISTANCE * math.cos(sweep)
  _add_arc(body, "three_point", (0.0, 0.0), THREE_POINT_DISTANCE,
           math.pi - sweep, math.pi + sweep, line_z, segments=72)
  line("three_point_right", meet, -corner, end, -corner)
  line("three_point_left", meet, corner, end, corner)

  # Boards and seating behind the hoop and along one side; the other side is
  # left open for the camera.
  back, side = end + _RUN_OFF, w + _RUN_OFF
  boards = (
      ("board_end", [back, -side, 0.0], [back + 0.06, side + 0.06, 0.4]),
      ("board_side", [far, side, 0.0], [back, side + 0.06, 0.4]),
  )
  for name, lo, hi in boards:
    add_box(body, name, lo, hi, _BOARD)
    add_box(body, f"{name}_trim", [lo[0] - 0.002, lo[1] - 0.002, 0.36],
            [hi[0] + 0.002, hi[1] + 0.002, 0.4], _BOARD_TRIM)
  gap = 0.5
  _add_seating(body, "stand_end", [back + gap, -side, 0.0],
               [0.0, side + gap, 0.0], axis=0)
  _add_seating(body, "stand_side", [far, side + gap, 0.0],
               [back + gap, 0.0, 0.0], axis=1)
  depth, height = gap + 5 * 0.55, 5.0
  add_box(body, "wall_end", [back + depth, -side, 0.0],
          [back + depth + 0.1, side + depth, height], _WALL)
  add_box(body, "wall_side", [far, side + depth, 0.0],
          [back + depth + 0.1, side + depth + 0.1, height], _WALL)


def dress(spec: mujoco.MjSpec) -> None:
  """Sets the lighting, the sky and the floor outside the court."""
  spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
  spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
  spec.visual.rgba.haze = [0.06, 0.06, 0.07, 1.0]
  spec.visual.quality.shadowsize = 8192
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  for texture in spec.textures:
    if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
      texture.rgb1 = [0.10, 0.10, 0.12]
      texture.rgb2 = [0.02, 0.02, 0.03]
  spec.add_material(name="surround", rgba=_SURROUND, reflectance=0.05)
  spec.geom("floor").material = "surround"
