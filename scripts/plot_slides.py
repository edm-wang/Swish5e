"""Draws the slide versions of the result figures: large type, no titles.

  python scripts/plot_slides.py

Reads `results/dr20_hard` and writes to `share/slides/`. The slide carries the
title and the takeaway, so these figures hold only the data and its labels.
"""

import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import patches
import numpy as np
from tensorboard.backend.event_processing import event_accumulator

sys.path.insert(0, os.path.dirname(__file__))
import plot_variations  # pylint: disable=g-import-not-at-top

from swish5e import arena

RESULTS = "results/dr20_hard"
ABLATION = "results/baseline_ablation"
OUTPUT = "share/slides"
BASELINE_RATE = 5.5  # Percent, from results/dr20_hard/eval_baseline.json.

TEXT = "#191919"
MUTED = "#666666"
BLUE = "#257de0"
ORANGE = "#f47230"
NAVY = "#14233f"
GRID = "#e6e6e6"
FAR = arena.HALF_LENGTH - arena.ENDLINE

plt.rcParams.update({"font.family": "Arial", "font.size": 15})


def _save(fig, name: str) -> None:
  os.makedirs(OUTPUT, exist_ok=True)
  fig.savefig(os.path.join(OUTPUT, name), facecolor="white",
              bbox_inches="tight", pad_inches=0.08)
  plt.close(fig)


def _percent_axis(ax) -> None:
  ax.set_ylim(0, 105)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels(["0%", "", "50%", "", "100%"])
  ax.grid(axis="y", color=GRID, linewidth=1)
  ax.set_axisbelow(True)
  for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
  ax.spines["bottom"].set_color("#bbbbbb")
  ax.tick_params(colors=MUTED, length=0, labelsize=14)


def training_curve() -> None:
  events = glob.glob(os.path.join(RESULTS, "events.out.tfevents.*"))
  accumulator = event_accumulator.EventAccumulator(
      events[0], size_guidance={"scalars": 0}
  )
  accumulator.Reload()
  scalars = accumulator.Scalars("Metrics/make")
  steps = np.array([s.step for s in scalars])
  rates = np.array([100 * s.value for s in scalars])
  # A short moving average: the raw curve is a thick noisy band.
  window = 15
  smooth = np.convolve(rates, np.ones(window) / window, mode="valid")
  fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=220)
  ax.fill_between(steps[window - 1:], smooth, color=ORANGE, alpha=0.10,
                  linewidth=0)
  ax.plot(steps[window - 1:], smooth, color=ORANGE, linewidth=3.5)
  ax.axhline(BASELINE_RATE, color=BLUE, linewidth=3, linestyle=(0, (4, 3)))
  ax.text(steps[-1], BASELINE_RATE + 4, "physics baseline", color=BLUE,
          ha="right", va="bottom", fontsize=15, fontweight="bold")
  ax.text(steps[-1] * 0.98, 58, "with learned correction", color=ORANGE,
          ha="right", va="center", fontsize=15, fontweight="bold")
  _percent_axis(ax)
  ax.set_xlim(0, steps[-1])
  ax.set_xticks([0, 1000, 2000, 3000])
  ax.set_xlabel("training iteration", color=MUTED, fontsize=14, labelpad=6)
  ax.set_ylabel("shots made", color=MUTED, fontsize=14)
  _save(fig, "training_curve.png")


def _load(key: str) -> dict[str, dict[float, float]]:
  rates = {"baseline": {}, "policy": {}}
  for path in glob.glob(os.path.join(RESULTS, f"eval_*_{key}*.json")):
    match = re.fullmatch(
        rf"eval_(\w+)_{key}(-?[\d.]+)\.json", os.path.basename(path)
    )
    if match and match.group(1) in rates:
      with open(path) as f:
        rates[match.group(1)][float(match.group(2))] = (
            100 * json.load(f)["make_rate"]
        )
  return rates


def _two_lines(ax, rates, label_at: float, policy_y: float) -> None:
  """Both make-rate lines, each labelled directly at x = `label_at`."""
  for name, color, label, height in (
      ("policy", ORANGE, "with learned correction", policy_y),
      ("baseline", BLUE, "physics baseline", None),
  ):
    xs = sorted(rates[name])
    ys = [rates[name][x] for x in xs]
    ax.plot(xs, ys, color=color, linewidth=3.5, marker="o", markersize=9,
            markeredgecolor="white", markeredgewidth=2, clip_on=False)
    if height is None:
      height = np.interp(label_at, xs, ys) + 12
    ax.text(label_at, height, label, color=color, fontsize=15,
            fontweight="bold", ha="center", va="center")
  _percent_axis(ax)
  ax.set_ylabel("shots made", color=MUTED, fontsize=14)


def by_distance() -> None:
  rates = _load("d")
  fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=220)
  for x, label in ((2.03, "free throw"), (3.24, "three-point")):
    ax.axvline(x, color="#bbbbbb", linewidth=1.2, linestyle=(0, (3, 3)))
    ax.text(x, 52, label, color=MUTED, fontsize=13, ha="center", va="center",
            rotation=90, backgroundcolor="white")
  _two_lines(ax, rates, label_at=4.6, policy_y=74)
  ax.set_xlabel("distance to the rim (m)", color=MUTED, fontsize=14, labelpad=6)
  _save(fig, "by_distance.png")


def by_angle() -> None:
  rates = _load("a")
  fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=220)
  _two_lines(ax, rates, label_at=0.0, policy_y=80)
  ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
  ax.set_xticklabels(["corner", "60°", "30°", "straight on", "30°", "60°",
                      "corner"])
  ax.set_xlabel("angle of the shot", color=MUTED, fontsize=14, labelpad=6)
  _save(fig, "by_angle.png")


def court_scatter() -> None:
  rng = np.random.default_rng(0)
  fig, ax = plt.subplots(figsize=(5.2, 4.9), dpi=220)
  plot_variations._draw_court(ax)  # pylint: disable=protected-access
  x, y = plot_variations._sample_positions(rng, 450)  # pylint: disable=protected-access
  ax.scatter(x, y, s=20, color=BLUE, alpha=0.8, linewidths=0, zorder=2)
  _save(fig, "court_positions.png")


def court_map() -> None:
  cmap = colors.LinearSegmentedColormap.from_list(
      "make", ["#ffffff", "#fde3d6", "#f9ae8a", ORANGE]
  )
  cell = 0.6
  xs = np.arange(-arena.HALF_WIDTH, arena.HALF_WIDTH + cell, cell)
  ys = np.arange(-FAR, 0.0 + cell, cell)
  for controller in ("baseline", "policy"):
    data = plot_variations._load_shots(RESULTS, controller)  # pylint: disable=protected-access
    total, _, _ = np.histogram2d(data["court_y"], data["court_x"], bins=(xs, ys))
    makes, _, _ = np.histogram2d(
        data["court_y"], data["court_x"], bins=(xs, ys), weights=data["scored"]
    )
    with np.errstate(invalid="ignore"):
      rate = np.where(total >= 5, 100 * makes / total, np.nan)
    fig, ax = plt.subplots(figsize=(5.2, 4.9), dpi=220)
    plot_variations._draw_court(ax, line="#333333", wood="white")  # pylint: disable=protected-access
    ax.pcolormesh(xs, ys, rate.T, cmap=cmap, vmin=0, vmax=100, zorder=1)
    for patch in ax.patches:
      if patch.get_zorder() != 0:
        patch.set_zorder(3)
    for line in ax.lines:
      line.set_zorder(3)
    _save(fig, f"court_map_{controller}.png")
  # The colour scale, on its own so the slide can place it.
  fig, ax = plt.subplots(figsize=(4.2, 0.55), dpi=220)
  fig.colorbar(
      plt.cm.ScalarMappable(norm=colors.Normalize(0, 100), cmap=cmap),
      cax=ax, orientation="horizontal",
  )
  ax.set_xticks([0, 50, 100])
  ax.set_xticklabels(["0%", "50%", "100% of shots made"])
  ax.tick_params(colors=MUTED, length=0, labelsize=13)
  ax.spines[:].set_visible(False)
  _save(fig, "court_map_scale.png")


def _box(ax, x, y, w, h, text, color, fill="white", size=15, weight="normal",
         text_color=TEXT):
  ax.add_patch(patches.FancyBboxPatch(
      (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
      facecolor=fill, edgecolor=color, linewidth=2.5,
  ))
  ax.text(x, y, text, ha="center", va="center", color=text_color,
          fontsize=size, fontweight=weight, linespacing=1.25)


def _arrow(ax, start, end, color=MUTED):
  ax.annotate("", xy=end, xytext=start, arrowprops=dict(
      arrowstyle="-|>", color=color, linewidth=2.5, mutation_scale=20,
      shrinkA=0, shrinkB=0,
  ))


def method() -> None:
  fig, ax = plt.subplots(figsize=(10, 3.65), dpi=220)
  ax.set_xlim(0, 11)
  ax.set_ylim(0, 4.0)
  ax.axis("off")
  top, low, w, h = 3.0, 0.95, 2.3, 1.15
  _box(ax, 1.35, top, w, h, "Physics plan\n(no air)", BLUE)
  _box(ax, 4.25, top, w, h, "Scripted\nswing", BLUE)
  ax.add_patch(patches.Circle((6.35, top), 0.3, facecolor="white",
                              edgecolor=MUTED, linewidth=2.5))
  ax.text(6.35, top, "+", ha="center", va="center", fontsize=20, color=TEXT)
  _box(ax, 9.0, top, 2.9, h, "UR5e in MuJoCo\nair, wind, motors", MUTED)
  _arrow(ax, (2.5, top), (3.1, top))
  _arrow(ax, (5.4, top), (6.05, top))
  _arrow(ax, (6.65, top), (7.55, top))
  _box(ax, 6.35, low, 3.6, h, "Learned correction\nPPO policy, 50 Hz", ORANGE,
       fill="#fef1ea", weight="bold")
  _arrow(ax, (6.35, low + h / 2), (6.35, top - 0.3), ORANGE)
  ax.plot([9.0, 9.0], [top - h / 2, low], color=ORANGE, linewidth=2.5)
  _arrow(ax, (9.0, low), (6.35 + 1.8, low), ORANGE)
  ax.text(8.35, low - 0.18, "joint state, hoop, wind", color=MUTED,
          fontsize=14, ha="left", va="top")
  _save(fig, "method.png")


def _ablation(name: str):
  return np.load(os.path.join(ABLATION, name + ".npz"))


def baseline_alone() -> None:
  """The baseline by itself as each unmodelled effect is switched on."""
  rows = (
      ("ideal", "Ideal: no air, exact motors"),
      ("gains10", "Motor gains off by up to 10%"),
      ("gains20", "Motor gains off by up to 20%"),
      ("drag", "Air drag"),
      ("drag_wind", "Air drag and wind"),
      ("everything", "All of them together"),
  )
  rates = [100 * _ablation(name)["scored"].mean() for name, _ in rows]
  fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=220)
  ys = np.arange(len(rows))[::-1]
  ax.barh(ys, [100] * len(rows), color="#f1f1f1", height=0.62)
  bar_colors = [NAVY] + [BLUE] * (len(rows) - 1)
  ax.barh(ys, rates, color=bar_colors, height=0.62)
  for y, rate, (_, label) in zip(ys, rates, rows):
    ax.text(-4, y, label, ha="right", va="center", color=TEXT, fontsize=17)
    ax.text(rate + 2.5, y, f"{rate:.0f}%", ha="left", va="center",
            color=TEXT, fontsize=20, fontweight="bold")
  ax.set_xlim(0, 100)
  ax.axis("off")
  _save(fig, "baseline_alone.png")


def baseline_by_distance() -> None:
  """The baseline's make rate by distance, in three conditions."""
  edges = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.5])
  centres = (edges[:-1] + edges[1:]) / 2
  fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=220)
  for name, label, color, height in (
      ("ideal", "ideal", NAVY, None),
      ("gains20", "motor gains ±20%", BLUE, 21),
      ("drag", "air drag", ORANGE, None),
  ):
    data = _ablation(name)
    distance = np.hypot(data["court_x"], data["court_y"])
    rates = [
        100 * data["scored"][(distance >= lo) & (distance < hi)].mean()
        for lo, hi in zip(edges, edges[1:])
    ]
    ax.plot(centres, rates, color=color, linewidth=3.5, marker="o",
            markersize=9, markeredgecolor="white", markeredgewidth=2,
            clip_on=False)
    x = {"ideal": 5.3, "gains20": 5.3, "drag": 2.15}[name]
    y = {"ideal": 75, "gains20": 14, "drag": 50}[name]
    ax.text(x, y, label, color=color, fontsize=15, fontweight="bold",
            ha="center" if name != "drag" else "left", va="center")
  _percent_axis(ax)
  ax.set_xlabel("distance to the rim (m)", color=MUTED, fontsize=14, labelpad=6)
  ax.set_ylabel("shots made", color=MUTED, fontsize=14)
  _save(fig, "baseline_by_distance.png")


def main() -> None:
  baseline_alone()
  baseline_by_distance()
  training_curve()
  by_distance()
  by_angle()
  court_scatter()
  court_map()
  method()
  print(f"wrote slide figures to {OUTPUT}")


if __name__ == "__main__":
  main()
