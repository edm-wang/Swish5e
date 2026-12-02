"""Visual dressing for the scene: court, lines, boards and seating.

Nothing here collides, so it does not change the physics. The key (the painted
lane in front of the hoop) is not here: it moves with the hoop and lives in
`objects.hoop_base`.
"""

import math

import mujoco

# Half-size of the court in metres; the robot stands on the centre spot.
COURT_HALF_LENGTH = 3.8
COURT_HALF_WIDTH = 2.6
LINE_WIDTH = 0.03
CENTRE_CIRCLE_RADIUS = 0.6

_WOOD = [0.80, 0.62, 0.40, 1.0]
_WOOD_DARK = [0.77, 0.59, 0.375, 1.0]
_SURROUND = [0.12, 0.20, 0.36, 1.0]
_LINE = [0.97, 0.97, 0.95, 1.0]
_BOARD = [0.10, 0.14, 0.24, 1.0]
_BOARD_TRIM = [0.95, 0.45, 0.19, 1.0]
_TIER = [0.16, 0.17, 0.20, 1.0]
_SEATS = ([0.14, 0.30, 0.55, 1.0], [0.17, 0.36, 0.63, 1.0])
_WALL = [0.07, 0.08, 0.10, 1.0]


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


def add_arc(body, name, centre, radius, start, end, z, rgba, segments=24):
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
        rgba=rgba,
    )


def _seating(world, name, lo, hi, axis, sign, tiers=5):
  """Stepped seating rising away from the court along `axis`."""
  depth, rise = 0.55, 0.38
  for k in range(tiers):
    tier_lo, tier_hi = list(lo), list(hi)
    near = (hi[axis] if sign > 0 else lo[axis]) + sign * depth * k
    tier_lo[axis] = min(near, near + sign * depth)
    tier_hi[axis] = max(near, near + sign * depth)
    top = 0.45 + rise * k
    tier_lo[2], tier_hi[2] = 0.0, top
    add_box(world, f"{name}_tier_{k}", tier_lo, tier_hi, _TIER)
    # A row of seats on each step, set back from its front edge.
    seat_lo, seat_hi = list(tier_lo), list(tier_hi)
    seat_lo[axis] = min(near + sign * 0.15, near + sign * depth)
    seat_hi[axis] = max(near + sign * 0.15, near + sign * depth)
    seat_lo[2], seat_hi[2] = top, top + 0.16
    add_box(world, f"{name}_seats_{k}", seat_lo, seat_hi, _SEATS[k % 2])


def dress(spec: mujoco.MjSpec, centre: tuple[float, float]) -> None:
  """Adds the court and its surroundings to `spec`, centred on `centre`."""
  world = spec.worldbody
  cx, cy = centre
  length, width = COURT_HALF_LENGTH, COURT_HALF_WIDTH

  spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
  spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
  spec.visual.rgba.haze = [0.05, 0.06, 0.08, 1.0]
  spec.visual.quality.shadowsize = 8192
  spec.visual.global_.offwidth = 1920
  spec.visual.global_.offheight = 1080
  for texture in spec.textures:
    if texture.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
      texture.rgb1 = [0.10, 0.11, 0.14]
      texture.rgb2 = [0.02, 0.02, 0.03]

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
  spec.add_material(name="surround", rgba=_SURROUND, reflectance=0.05)
  spec.geom("floor").material = "surround"

  # Layers above the floor plane: wood, then paint.
  add_box(
      world, "court", [cx - length, cy - width, 0.0],
      [cx + length, cy + width, 0.002], [1, 1, 1, 1], material="court_wood",
  )
  paint, half = 0.004, LINE_WIDTH / 2
  for name, y in (("sideline_right", cy - width), ("sideline_left", cy + width)):
    add_box(world, name, [cx - length, y - half, 0.0],
            [cx + length, y + half, paint], _LINE)
  for name, x in (("endline_back", cx - length), ("halfway", cx),
                  ("endline_front", cx + length)):
    add_box(world, name, [x - half, cy - width, 0.0],
            [x + half, cy + width, paint], _LINE)
  add_arc(world, "centre_circle", (cx, cy), CENTRE_CIRCLE_RADIUS, 0.0,
          2 * math.pi, paint, _LINE, segments=40)

  # Boards and seating on three sides; the fourth is left open for the camera.
  edge_x, edge_y = length + 0.5, width + 0.5
  boards = (
      ("board_left", [cx - edge_x, cy + edge_y, 0.0],
       [cx + edge_x, cy + edge_y + 0.06, 0.4]),
      ("board_front", [cx + edge_x, cy - edge_y, 0.0],
       [cx + edge_x + 0.06, cy + edge_y, 0.4]),
      ("board_back", [cx - edge_x - 0.06, cy - edge_y, 0.0],
       [cx - edge_x, cy + edge_y, 0.4]),
  )
  for name, lo, hi in boards:
    add_box(world, name, lo, hi, _BOARD)
    add_box(world, f"{name}_trim", [lo[0] - 0.002, lo[1] - 0.002, 0.34],
            [hi[0] + 0.002, hi[1] + 0.002, 0.4], _BOARD_TRIM)
  gap = 0.5
  _seating(world, "stand_left", [cx - edge_x, 0, 0],
           [cx + edge_x, cy + edge_y + gap, 0], axis=1, sign=1)
  _seating(world, "stand_front", [0, cy - edge_y, 0],
           [cx + edge_x + gap, cy + edge_y, 0], axis=0, sign=1)
  _seating(world, "stand_back", [cx - edge_x - gap, cy - edge_y, 0],
           [0, cy + edge_y, 0], axis=0, sign=-1)
  far_x, far_y, height = edge_x + gap + 2.75, edge_y + gap + 2.75, 5.0
  add_box(world, "wall_left", [cx - far_x, cy + far_y, 0.0],
          [cx + far_x, cy + far_y + 0.1, height], _WALL)
  add_box(world, "wall_front", [cx + far_x, cy - edge_y, 0.0],
          [cx + far_x + 0.1, cy + far_y, height], _WALL)
  add_box(world, "wall_back", [cx - far_x - 0.1, cy - edge_y, 0.0],
          [cx - far_x, cy + far_y, height], _WALL)
