"""Figures of what varies from shot to shot, and of results across the court.

  python scripts/plot_variations.py --output=results/dr20_hard \
      [--shots=results/dr20_hard]

Writes `variations.png`: where the robot stands, and the ranges of rim
height, wind, ball weight and motor gains. With `--shots`, a directory of
`shots_<controller>_<seed>.npz` files from `scripts/evaluate.py`, it also
writes `court_map.png`: make rate by where the robot stands.
"""

import glob
import os

from absl import app
from absl import flags
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np

from swish5e import arena
from swish5e import objects

_OUTPUT = flags.DEFINE_string("output", None, "Output directory.", required=True)
_SHOTS = flags.DEFINE_string("shots", None, "Directory of shots_*.npz files.")
_WIND = flags.DEFINE_float("wind_speed", 3.0, "Largest wind speed (m/s).")
_WEIGHT = flags.DEFINE_float("ball_weight_variation", 0.3, "Ball weight range.")
_GAINS = flags.DEFINE_float("gain_randomization", 0.2, "Motor gain range.")
_HEIGHTS = (0.9, 1.5)
_MIN_DISTANCE = 1.0

_TEXT = "#191919"
_MUTED = "#666666"
_BLUE = "#257de0"
_ORANGE = "#f47230"
_WOOD = "#f3dfc1"
_LINE = "#8a6f4d"
_FAR = arena.HALF_LENGTH - arena.ENDLINE  # Rim to the halfway line.


def _draw_court(ax, line=_LINE, wood=_WOOD) -> None:
  """Half court seen from above, hoop at the top. Units are metres."""
  w, end = arena.HALF_WIDTH, arena.ENDLINE
  style = dict(fill=False, edgecolor=line, linewidth=1.3)
  ax.add_patch(patches.Rectangle(
      (-w, -_FAR), 2 * w, _FAR + end, facecolor=wood, edgecolor=line,
      linewidth=1.3, zorder=0,
  ))
  key, ft = arena.KEY_HALF_WIDTH, arena.FREE_THROW_DISTANCE
  ax.add_patch(patches.Rectangle((-key, -ft), 2 * key, ft + end, **style))
  ax.add_patch(patches.Arc(
      (0, -ft), 2 * arena.CIRCLE_RADIUS, 2 * arena.CIRCLE_RADIUS,
      theta1=180, theta2=360, edgecolor=line, linewidth=1.3,
  ))
  ax.add_patch(patches.Arc(
      (0, -_FAR), 2 * arena.CIRCLE_RADIUS, 2 * arena.CIRCLE_RADIUS,
      theta1=0, theta2=180, edgecolor=line, linewidth=1.3,
  ))
  # Three-point line: an arc around the rim, straight in the corners.
  r, corner = arena.THREE_POINT_DISTANCE, arena.THREE_POINT_CORNER
  meet = np.degrees(np.arccos(corner / r))
  ax.add_patch(patches.Arc(
      (0, 0), 2 * r, 2 * r, theta1=180 + meet, theta2=360 - meet,
      edgecolor=line, linewidth=1.3,
  ))
  drop = -np.sqrt(r**2 - corner**2)
  for side in (-corner, corner):
    ax.plot([side, side], [end, drop], color=line, linewidth=1.3)
  # Backboard and rim.
  ax.plot([-0.22, 0.22], [0.16, 0.16], color=_TEXT, linewidth=2.5)
  ax.add_patch(patches.Circle(
      (0, 0), objects.RIM_RADIUS, fill=False, edgecolor=_ORANGE, linewidth=2,
  ))
  ax.set_xlim(-w - 0.15, w + 0.15)
  ax.set_ylim(-_FAR - 0.15, end + 0.15)
  ax.set_aspect("equal")
  ax.axis("off")


def _sample_positions(rng, count):
  """Robot spots as the resetter draws them, in the court's frame."""
  out = rng.uniform(0.0, _FAR, count)
  across = rng.uniform(-arena.HALF_WIDTH, arena.HALF_WIDTH, count)
  distance = np.hypot(out, across)
  scale = np.maximum(distance, _MIN_DISTANCE) / distance
  return across * scale, -out * scale


def _range_bar(ax, low, high, nominal, title, labels, limits) -> None:
  """A horizontal range with its nominal value marked."""
  ax.plot(limits, [0, 0], color="#dddddd", linewidth=6, solid_capstyle="round")
  ax.plot([low, high], [0, 0], color=_BLUE, linewidth=6, solid_capstyle="round")
  if nominal is not None:
    ax.plot([nominal], [0], marker="o", markersize=9, color="white",
            markeredgecolor=_TEXT, markeredgewidth=1.5, zorder=3)
  for x, label in zip((low, high), labels):
    ax.text(x, -0.55, label, ha="center", va="top", color=_TEXT, fontsize=10)
  ax.set_title(title, loc="left", color=_TEXT, fontsize=11, fontweight="bold")
  ax.set_xlim(limits[0] - 0.08 * (limits[1] - limits[0]),
              limits[1] + 0.08 * (limits[1] - limits[0]))
  ax.set_ylim(-1.6, 0.8)
  ax.axis("off")


def plot_variations(output: str) -> None:
  rng = np.random.default_rng(0)
  fig = plt.figure(figsize=(10.5, 5.6), dpi=200)
  grid = fig.add_gridspec(5, 2, width_ratios=[1.05, 1], hspace=0.9, wspace=0.2)
  court = fig.add_subplot(grid[:, 0])
  _draw_court(court)
  x, y = _sample_positions(rng, 500)
  court.scatter(x, y, s=9, color=_BLUE, alpha=0.75, linewidths=0, zorder=2)
  court.set_title(
      "Robot position: anywhere on the half court\n",
      loc="left", color=_TEXT, fontsize=11, fontweight="bold", pad=2,
  )
  court.text(
      0, 1.0, "500 sampled shots; 1 m to 7 m from the rim, up to 90° off"
      " straight on", transform=court.transAxes, color=_MUTED, fontsize=9,
      va="bottom",
  )

  wind = fig.add_subplot(grid[0:2, 1])
  speed = rng.uniform(0, _WIND.value, 400)
  heading = rng.uniform(-np.pi, np.pi, 400)
  wind.scatter(speed * np.cos(heading), speed * np.sin(heading), s=7,
               color=_BLUE, alpha=0.7, linewidths=0)
  for radius in (1, 2, 3):
    if radius <= _WIND.value:
      wind.add_patch(patches.Circle((0, 0), radius, fill=False,
                                    edgecolor="#cccccc", linewidth=0.8))
  wind.text(_WIND.value + 0.25, 0, f"{_WIND.value:g} m/s", color=_MUTED,
            fontsize=9, va="center")
  limit = _WIND.value * 1.15
  wind.set_xlim(-limit * 2.4, limit * 2.4)
  wind.set_ylim(-limit, limit)
  wind.set_aspect("equal")
  wind.axis("off")
  wind.set_title(
      f"Wind: any direction, up to {_WIND.value:g} m/s (plus air drag)",
      loc="left", color=_TEXT, fontsize=11, fontweight="bold",
  )

  low, high = _HEIGHTS
  _range_bar(
      fig.add_subplot(grid[2, 1]), low, high, None,
      "Rim height", (f"{low} m", f"{high} m"), (0.6, 1.8),
  )
  weight, gains = _WEIGHT.value, _GAINS.value
  _range_bar(
      fig.add_subplot(grid[3, 1]), 1 - weight, 1 + weight, 1.0,
      "Ball weight", (f"−{100 * weight:.0f}%", f"+{100 * weight:.0f}%"),
      (0.5, 1.5),
  )
  _range_bar(
      fig.add_subplot(grid[4, 1]), 1 - gains, 1 + gains, 1.0,
      "Motor gains (stiffness and damping of each joint)",
      (f"−{100 * gains:.0f}%", f"+{100 * gains:.0f}%"), (0.5, 1.5),
  )
  fig.savefig(os.path.join(output, "variations.png"), facecolor="white",
              bbox_inches="tight")
  plt.close(fig)


def _load_shots(directory: str, controller: str):
  files = sorted(glob.glob(os.path.join(directory, f"shots_{controller}_*.npz")))
  if not files:
    return None
  parts = [np.load(f) for f in files]
  return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def plot_court_map(directory: str, output: str) -> None:
  names = {"baseline": "Calibrated physics baseline", "policy": "Residual PPO"}
  shots = {c: _load_shots(directory, c) for c in names}
  if any(v is None for v in shots.values()):
    return
  fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.4), dpi=200)
  cell = 0.6
  xs = np.arange(-arena.HALF_WIDTH, arena.HALF_WIDTH + cell, cell)
  ys = np.arange(-_FAR, 0.0 + cell, cell)
  for ax, (controller, name) in zip(axes, names.items()):
    data = shots[controller]
    # Court frame: the court runs along -x from the rim, y is across it.
    across, out, made = data["court_y"], data["court_x"], data["scored"]
    total, _, _ = np.histogram2d(across, out, bins=(xs, ys))
    makes, _, _ = np.histogram2d(across, out, bins=(xs, ys), weights=made)
    with np.errstate(invalid="ignore"):
      rate = np.where(total >= 5, 100 * makes / total, np.nan)
    _draw_court(ax, line="#333333", wood="white")
    mesh = ax.pcolormesh(xs, ys, rate.T, cmap="Blues", vmin=0, vmax=100,
                         zorder=1, alpha=0.95)
    _draw_lines_only(ax)
    ax.set_title(
        f"{name}\n{100 * made.mean():.0f}% of {len(made):,} shots",
        loc="left", color=_TEXT, fontsize=12, fontweight="bold",
    )
  bar = fig.colorbar(mesh, ax=axes, fraction=0.03, pad=0.02)
  bar.set_label("Make rate where the robot stands (%)", color=_MUTED)
  bar.outline.set_visible(False)
  fig.savefig(os.path.join(output, "court_map.png"), facecolor="white",
              bbox_inches="tight")
  plt.close(fig)


def _draw_lines_only(ax) -> None:
  """Redraws the court lines over a filled map."""
  limits = ax.get_xlim(), ax.get_ylim()
  for patch in list(ax.patches):
    if patch.get_zorder() == 0:
      continue
    patch.set_zorder(3)
  for line in ax.lines:
    line.set_zorder(3)
  ax.set_xlim(limits[0])
  ax.set_ylim(limits[1])


def main(argv):
  del argv
  os.makedirs(_OUTPUT.value, exist_ok=True)
  plot_variations(_OUTPUT.value)
  if _SHOTS.value:
    plot_court_map(_SHOTS.value, _OUTPUT.value)
  print(f"wrote figures to {_OUTPUT.value}")


if __name__ == "__main__":
  app.run(main)
