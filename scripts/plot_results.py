"""Draws the result figures for one run from its evaluation files.

  python scripts/plot_results.py --results=results/dr20_v1

Reads `eval_<controller>_r<randomization>.json` (from evaluate.py) and the
TensorBoard event file in the results directory, and writes
`robustness.png`, `miss_distance.png`, `summary.png` and `training_curve.png`
there. If the directory holds `eval_<controller>_d<distance>.json` files (from
slurm/distances.sh) it also writes `distance.png`. With `--compare=<another results directory>` it also writes
`training_length.png`, which sets that run's policy beside this one's.
"""

import glob
import json
import os
import re

from absl import app
from absl import flags
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator

_RESULTS = flags.DEFINE_string("results", None, "Results directory.", required=True)
_TRAIN_RANDOMIZATION = flags.DEFINE_float(
    "train_randomization", 0.2, "Gain randomization the policy trained with."
)

_COMPARE = flags.DEFINE_string(
    "compare", None, "Results directory of a second run of the same setup."
)
_DISTANCES_ONLY = flags.DEFINE_bool(
    "distances_only", False, "Draw only the make rate against distance."
)
_TRAINED_ON = flags.DEFINE_string(
    "trained_on", "", "Distances the policy trained on, e.g. '1.5-2.5 m'."
)
# Court lines at the scale of the mini hoop (see swish5e/arena.py).
_COURT_LINES = {"free-throw line": 2.03, "three-point line": 3.24}
_BASELINE_RATE = flags.DEFINE_float(
    "baseline_rate", None,
    "Baseline make rate (0-1) for the training curve, when the directory has"
    " no eval_baseline_r<level>.json.",
)
_CURVE_ONLY = flags.DEFINE_bool(
    "curve_only", False, "Only draw the training curve."
)
_MAKE_RADIUS_CM = flags.DEFINE_float(
    "make_radius_cm", 7.0,
    "Largest miss distance that still scores: rim radius minus ball radius.",
)

_TEXT = "#191919"
_MUTED = "#666666"
_GRID = "#e6e6e6"
# Colour follows the controller in every figure.
_SERIES = {
    "baseline": ("Calibrated physics baseline", "#257de0"),
    "policy": ("Residual PPO", "#f47230"),
}


def _style(ax) -> None:
  for side in ("top", "right"):
    ax.spines[side].set_visible(False)
  for side in ("left", "bottom"):
    ax.spines[side].set_color(_GRID)
  ax.tick_params(colors=_MUTED, length=0, labelsize=11)
  ax.grid(axis="y", color=_GRID, linewidth=1)
  ax.set_axisbelow(True)


def _load_evals(results: str, key: str = "r") -> dict[str, dict[float, dict]]:
  """Evaluations by controller and level: `r` files or `d` (distance) files."""
  evals = {name: {} for name in _SERIES}
  for path in glob.glob(os.path.join(results, f"eval_*_{key}*.json")):
    match = re.fullmatch(
        rf"eval_(\w+)_{key}(-?[\d.]+)\.json", os.path.basename(path)
    )
    if match and match.group(1) in evals:
      with open(path) as f:
        evals[match.group(1)][float(match.group(2))] = json.load(f)
  return evals


def plot_robustness(results: str) -> None:
  evals = _load_evals(results)
  shots = next(iter(evals["baseline"].values()))["shots"]
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  for name, (label, color) in _SERIES.items():
    levels = sorted(evals[name])
    rates = [100 * evals[name][level]["make_rate"] for level in levels]
    xs = [100 * level for level in levels]
    ax.plot(
        xs, rates, color=color, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label=label, clip_on=False,
    )
    above = name == "policy"
    for x, rate in zip(xs, rates):
      ax.annotate(
          f"{rate:.0f}%", (x, rate), textcoords="offset points",
          xytext=(0, 11 if above else -19), ha="center", color=_TEXT,
          fontsize=11,
      )
  ax.set_ylim(0, 112)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  ticks = [100 * level for level in sorted(evals["baseline"])]
  ax.set_xticks(ticks)
  ax.set_xticklabels(["none"] + [f"±{t:.0f}%" for t in ticks[1:]])
  ax.set_xlabel(
      "Actuator gain randomization", color=_MUTED, fontsize=11, labelpad=8
  )
  ax.set_title(
      "Make rate as the arm's actuator gains vary", loc="left", color=_TEXT,
      fontsize=14, fontweight="bold", pad=26,
  )
  ax.text(
      0, 1.04,
      f"{shots} shots per point at unseen hoop positions; policy trained at"
      f" ±{100 * _TRAIN_RANDOMIZATION.value:.0f}%",
      transform=ax.transAxes, color=_MUTED, fontsize=10,
  )
  _style(ax)
  ax.legend(
      frameon=False, loc="lower left", fontsize=11, labelcolor=_TEXT,
      bbox_to_anchor=(0.0, 0.02),
  )
  fig.tight_layout()
  fig.savefig(os.path.join(results, "robustness.png"), facecolor="white")
  plt.close(fig)


def plot_training_curve(results: str) -> None:
  events = glob.glob(os.path.join(results, "events.out.tfevents.*"))
  if not events:
    return
  accumulator = event_accumulator.EventAccumulator(
      events[0], size_guidance={"scalars": 0}
  )
  accumulator.Reload()
  scalars = accumulator.Scalars("Metrics/make")
  steps = [s.step for s in scalars]
  rates = [100 * s.value for s in scalars]
  level = _TRAIN_RANDOMIZATION.value
  baseline = _load_evals(results)["baseline"].get(level)

  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  label, color = _SERIES["policy"]
  ax.plot(steps, rates, color=color, linewidth=2, label=f"{label} (training)")
  ax.annotate(
      f"{rates[-1]:.0f}%", (steps[-1], rates[-1]), textcoords="offset points",
      xytext=(6, 0), va="center", color=_TEXT, fontsize=11,
  )
  if baseline is None and _BASELINE_RATE.value is not None:
    baseline = {"make_rate": _BASELINE_RATE.value}
  if baseline is not None:
    label, color = _SERIES["baseline"]
    rate = 100 * baseline["make_rate"]
    ax.axhline(rate, color=color, linewidth=2, linestyle=(0, (4, 3)), label=label)
    ax.annotate(
        f"{rate:.0f}%", (steps[-1], rate), textcoords="offset points",
        xytext=(6, 0), va="center", color=_TEXT, fontsize=11,
    )
  ax.set_ylim(0, 100)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  ax.set_xlim(0, steps[-1])
  ax.set_xlabel("PPO iteration", color=_MUTED, fontsize=11, labelpad=8)
  ax.set_title(
      "Make rate during training", loc="left", color=_TEXT, fontsize=14,
      fontweight="bold", pad=26,
  )
  conditions = f"Actuator gains randomized by ±{100 * level:.0f}%"
  if _TRAINED_ON.value:
    conditions = f"Trained on {_TRAINED_ON.value}"
  ax.text(
      0, 1.04, f"{conditions}; includes exploration noise",
      transform=ax.transAxes, color=_MUTED, fontsize=10,
  ).set_in_layout(False)
  _style(ax)
  ax.legend(
      frameon=False, loc="lower right", fontsize=11, labelcolor=_TEXT,
      bbox_to_anchor=(1.0, 0.24),
  )
  fig.tight_layout()
  fig.savefig(os.path.join(results, "training_curve.png"), facecolor="white")
  plt.close(fig)


def _titles(ax, title: str, subtitle: str) -> None:
  lines = subtitle.count("\n") + 1
  ax.set_title(
      title, loc="left", color=_TEXT, fontsize=14, fontweight="bold",
      pad=12 + 14 * lines,
  )
  # Kept out of the layout so that a long subtitle cannot squeeze the axes.
  ax.text(
      0, 1.04, subtitle, transform=ax.transAxes, color=_MUTED, fontsize=10,
      va="bottom",
  ).set_in_layout(False)


def _level_ticks(ax, levels: list[float]) -> None:
  ticks = [100 * level for level in levels]
  ax.set_xticks(ticks)
  ax.set_xticklabels(["none"] + [f"±{t:.0f}%" for t in ticks[1:]])
  ax.set_xlabel(
      "Actuator gain randomization", color=_MUTED, fontsize=11, labelpad=8
  )


def plot_miss_distance(results: str) -> None:
  evals = _load_evals(results)
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  for name, (label, color) in _SERIES.items():
    levels = sorted(evals[name])
    miss = [100 * evals[name][level]["mean_miss_dist_m"] for level in levels]
    xs = [100 * level for level in levels]
    ax.plot(
        xs, miss, color=color, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label=label, clip_on=False,
    )
    # The policy's points sit just under the scoring line; label them below.
    offset = -19 if name == "policy" else 11
    for x, value in zip(xs, miss):
      ax.annotate(
          f"{value:.0f} cm", (x, value), textcoords="offset points",
          xytext=(0, offset), ha="center", color=_TEXT, fontsize=11,
      )
  radius = _MAKE_RADIUS_CM.value
  ax.axhline(radius, color=_MUTED, linewidth=1, linestyle=(0, (4, 3)))
  ax.text(
      (xs[1] + xs[2]) / 2, radius + 1.5,
      f"a shot scores inside {radius:.0f} cm",
      ha="center", va="bottom", color=_MUTED, fontsize=10,
  )
  ax.set_ylim(-9, 85)
  ax.set_yticks([0, 20, 40, 60, 80])
  ax.set_yticklabels([f"{v} cm" for v in (0, 20, 40, 60, 80)])
  _level_ticks(ax, sorted(evals["baseline"]))
  _titles(
      ax, "How far shots pass from the centre of the rim",
      "Mean distance from the rim centre where the ball crosses the rim's"
      " height",
  )
  _style(ax)
  ax.legend(frameon=False, loc="upper left", fontsize=11, labelcolor=_TEXT)
  fig.tight_layout()
  fig.savefig(os.path.join(results, "miss_distance.png"), facecolor="white")
  plt.close(fig)


def plot_summary(results: str) -> None:
  """Four bars: each step of the argument at one glance."""
  evals = _load_evals(results)
  level = _TRAIN_RANDOMIZATION.value
  path = os.path.join(results, "eval_uncalibrated_r0.0.json")
  if not os.path.exists(path):
    return
  with open(path) as f:
    uncalibrated = json.load(f)
  blue, orange = _SERIES["baseline"][1], _SERIES["policy"][1]
  varied = f"gains vary ±{100 * level:.0f}%"
  bars = [
      ("Physics only\nnominal arm", uncalibrated["make_rate"], blue),
      ("+ one fitted gain\nnominal arm", evals["baseline"][0.0]["make_rate"],
       blue),
      (f"+ one fitted gain\n{varied}", evals["baseline"][level]["make_rate"],
       blue),
      (f"+ residual PPO\n{varied}", evals["policy"][level]["make_rate"],
       orange),
  ]
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  for i, (_, rate, color) in enumerate(bars):
    ax.bar(i, 100 * rate, width=0.55, color=color)
    ax.annotate(
        f"{100 * rate:.0f}%", (i, 100 * rate), textcoords="offset points",
        xytext=(0, 6), ha="center", color=_TEXT, fontsize=13,
        fontweight="bold",
    )
  ax.set_xticks(range(len(bars)))
  ax.set_xticklabels([label for label, _, _ in bars])
  ax.set_ylim(0, 112)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  _titles(
      ax, "Make rate at each step",
      f"{uncalibrated['shots']} shots per bar at the same unseen hoop"
      " positions",
  )
  _style(ax)
  ax.tick_params(axis="x", colors=_TEXT)
  fig.tight_layout()
  fig.savefig(os.path.join(results, "summary.png"), facecolor="white")
  plt.close(fig)


def _iterations(results: str) -> int | None:
  events = glob.glob(os.path.join(results, "events.out.tfevents.*"))
  if not events:
    return None
  accumulator = event_accumulator.EventAccumulator(
      events[0], size_guidance={"scalars": 0}
  )
  accumulator.Reload()
  return accumulator.Scalars("Metrics/make")[-1].step + 1


def plot_training_length(results: str, other: str) -> None:
  """Make rate of two runs that differ in how long they trained."""
  runs = sorted(
      ((_iterations(d), _load_evals(d)["policy"]) for d in (results, other)),
      key=lambda run: run[0],
  )
  baseline = _load_evals(results)["baseline"]
  series = [
      (_SERIES["baseline"][0], _SERIES["baseline"][1], baseline, -19, 1),
      (f"Residual PPO, {runs[0][0]} iterations", "#f9ae8a", runs[0][1], -19,
       2),
      (f"Residual PPO, {runs[1][0]} iterations", _SERIES["policy"][1],
       runs[1][1], 11, 1),
  ]
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  # The last field is the first point to label; earlier points coincide.
  for label, color, evals, offset, first in series:
    levels = sorted(evals)
    xs = [100 * level for level in levels]
    rates = [100 * evals[level]["make_rate"] for level in levels]
    ax.plot(
        xs, rates, color=color, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label=label, clip_on=False,
    )
    for x, rate in zip(xs[first:], rates[first:]):
      ax.annotate(
          f"{rate:.0f}%", (x, rate), textcoords="offset points",
          xytext=(0, offset), ha="center", color=_TEXT, fontsize=11,
      )
  ax.set_ylim(0, 112)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  _level_ticks(ax, sorted(baseline))
  _titles(
      ax, "Longer training holds up under larger gain changes",
      "One run of each length; both trained at"
      f" ±{100 * _TRAIN_RANDOMIZATION.value:.0f}%",
  )
  _style(ax)
  ax.legend(
      frameon=False, loc="center right", fontsize=11, labelcolor=_TEXT,
      bbox_to_anchor=(1.0, 0.45),
  )
  fig.tight_layout()
  fig.savefig(os.path.join(results, "training_length.png"), facecolor="white")
  plt.close(fig)


def plot_distance(results: str) -> None:
  evals = _load_evals(results, key="d")
  if not evals["baseline"]:
    return
  shots = next(iter(evals["baseline"].values()))["shots"]
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  for label, x in _COURT_LINES.items():
    ax.axvline(x, color=_MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(
        x, 113, label, ha="center", va="bottom", color=_MUTED, fontsize=10,
        backgroundcolor="white",
    )
  for name, (label, color) in _SERIES.items():
    xs = sorted(evals[name])
    rates = [100 * evals[name][x]["make_rate"] for x in xs]
    ax.plot(
        xs, rates, color=color, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label=label, clip_on=False,
    )
    above = name == "policy"
    for x, rate in zip(xs, rates):
      if x in _COURT_LINES.values() or x in (xs[0], xs[-1]):
        ax.annotate(
            f"{rate:.0f}%", (x, rate), textcoords="offset points",
            xytext=(0, 9 if above or rate < 15 else -17), ha="center",
            color=_TEXT, fontsize=11,
        )
  ax.set_ylim(0, 122)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  ax.set_xlabel(
      "Distance from the robot to the rim (m)", color=_MUTED, fontsize=11,
      labelpad=8,
  )
  subtitle = (
      f"{shots} shots per point; actuator gains vary by"
      f" ±{100 * _TRAIN_RANDOMIZATION.value:.0f}%"
  )
  if _TRAINED_ON.value:
    subtitle += f"\nPolicy trained on {_TRAINED_ON.value}"
  _titles(ax, "Make rate by shooting distance", subtitle)
  _style(ax)
  ax.legend(frameon=False, loc="center left", fontsize=11, labelcolor=_TEXT)
  fig.tight_layout()
  fig.savefig(os.path.join(results, "distance.png"), facecolor="white")
  plt.close(fig)


def plot_angle(results: str) -> None:
  evals = _load_evals(results, key="a")
  if not evals["baseline"]:
    return
  shots = next(iter(evals["baseline"].values()))["shots"]
  fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
  for name, (label, color) in _SERIES.items():
    xs = sorted(evals[name])
    rates = [100 * evals[name][x]["make_rate"] for x in xs]
    ax.plot(
        xs, rates, color=color, linewidth=2, marker="o", markersize=8,
        markeredgecolor="white", markeredgewidth=2, label=label, clip_on=False,
    )
    above = name == "policy"
    for x, rate in zip(xs, rates):
      if x in (xs[0], 0.0, xs[-1]):
        ax.annotate(
            f"{rate:.0f}%", (x, rate), textcoords="offset points",
            xytext=(0, 9 if above or rate < 15 else -17), ha="center",
            color=_TEXT, fontsize=11,
        )
  ax.set_ylim(0, 122)
  ax.set_yticks([0, 25, 50, 75, 100])
  ax.set_yticklabels([f"{v}%" for v in (0, 25, 50, 75, 100)])
  xs = sorted(evals["baseline"])
  ticks = [x for x in xs if x % 30 == 0]
  ax.set_xticks(ticks)
  ax.set_xticklabels([f"{x:+.0f}°" if x else "0°" for x in ticks])
  ax.set_xlabel(
      "Angle of the shot from straight on (0° faces the backboard)",
      color=_MUTED, fontsize=11, labelpad=8,
  )
  subtitle = (
      f"{shots} shots per point; actuator gains vary by"
      f" ±{100 * _TRAIN_RANDOMIZATION.value:.0f}%"
  )
  if _TRAINED_ON.value:
    subtitle += f"\nPolicy trained on {_TRAINED_ON.value}"
  _titles(ax, "Make rate by shot angle", subtitle)
  _style(ax)
  ax.legend(frameon=False, loc="center left", fontsize=11, labelcolor=_TEXT)
  fig.tight_layout()
  fig.savefig(os.path.join(results, "angle.png"), facecolor="white")
  plt.close(fig)


def main(argv):
  del argv
  if _CURVE_ONLY.value:
    plot_training_curve(_RESULTS.value)
    print(f"wrote training_curve.png to {_RESULTS.value}")
    return
  plot_distance(_RESULTS.value)
  plot_angle(_RESULTS.value)
  if _DISTANCES_ONLY.value:
    print(f"wrote distance.png and angle.png to {_RESULTS.value}")
    return
  plot_robustness(_RESULTS.value)
  plot_training_curve(_RESULTS.value)
  plot_miss_distance(_RESULTS.value)
  plot_summary(_RESULTS.value)
  if _COMPARE.value:
    plot_training_length(_RESULTS.value, _COMPARE.value)
  print(f"wrote figures to {_RESULTS.value}")


if __name__ == "__main__":
  app.run(main)
