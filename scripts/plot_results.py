"""Draws the result figures for one run from its evaluation files.

  python scripts/plot_results.py --results=results/dr20_v1

Reads `eval_<controller>_r<randomization>.json` (from evaluate.py) and the
TensorBoard event file in the results directory, and writes
`robustness.png` and `training_curve.png` there.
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


def _load_evals(results: str) -> dict[str, dict[float, dict]]:
  evals = {name: {} for name in _SERIES}
  for path in glob.glob(os.path.join(results, "eval_*_r*.json")):
    match = re.fullmatch(r"eval_(\w+)_r([\d.]+)\.json", os.path.basename(path))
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
  ax.text(
      0, 1.04,
      f"Actuator gains randomized by ±{100 * level:.0f}%; training episodes"
      " include exploration noise",
      transform=ax.transAxes, color=_MUTED, fontsize=10,
  )
  _style(ax)
  ax.legend(frameon=False, loc="upper left", fontsize=11, labelcolor=_TEXT)
  fig.tight_layout()
  fig.savefig(os.path.join(results, "training_curve.png"), facecolor="white")
  plt.close(fig)


def main(argv):
  del argv
  plot_robustness(_RESULTS.value)
  plot_training_curve(_RESULTS.value)
  print(f"wrote figures to {_RESULTS.value}")


if __name__ == "__main__":
  app.run(main)
