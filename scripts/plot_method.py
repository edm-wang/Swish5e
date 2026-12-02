"""Draws the control diagram: the scripted baseline and the learned residual.

  python scripts/plot_method.py --output=docs/method.png
"""

from absl import app
from absl import flags
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches

from swish5e.tasks.shot import task

_RESIDUAL = flags.DEFINE_float(
    "residual_scale", 0.5, "Largest joint offset of the policy, in radians."
)
_OUTPUT = flags.DEFINE_string("output", "docs/method.png", "Output png.")

_TEXT = "#191919"
_MUTED = "#666666"
_BLUE = "#257de0"
_ORANGE = "#f47230"
_ROW = 3.0
_POLICY_ROW = 1.0
_HEIGHT = 1.0


def _box(ax, x, y, width, text, color):
  ax.add_patch(
      patches.FancyBboxPatch(
          (x - width / 2, y - _HEIGHT / 2), width, _HEIGHT,
          boxstyle="round,pad=0,rounding_size=0.08", facecolor="white",
          edgecolor=color, linewidth=2,
      )
  )
  ax.text(x, y, text, ha="center", va="center", color=_TEXT, fontsize=10)


def _arrow(ax, start, end, color=_MUTED):
  ax.annotate(
      "", xy=end, xytext=start,
      arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.5,
                      shrinkA=0, shrinkB=0),
  )


def main(argv):
  del argv
  hz = round(1 / task.CONTROL_TIMESTEP)
  angle = round(task.LAUNCH_ANGLE * 180 / 3.141592653589793)
  fig, ax = plt.subplots(figsize=(12, 4.2), dpi=200)
  ax.set_xlim(0, 12)
  ax.set_ylim(0, 4.2)
  ax.axis("off")

  width = 1.6
  baseline = [
      (0.9, "Hoop position"),
      (2.9, f"Projectile model\n(no air): release\nspeed at {angle}°"),
      (4.9, "Arm Jacobian\njoint velocities\nat release"),
      (6.9, f"Scripted swing\n{task.HOLD_TIME} s hold,\n{task.SWING_TIME} s swing"),
  ]
  for x, text in baseline:
    _box(ax, x, _ROW, width, text, _BLUE)
  for (x, _), (nxt, _) in zip(baseline, baseline[1:]):
    _arrow(ax, (x + width / 2, _ROW), (nxt - width / 2, _ROW))

  sum_x, radius = 8.15, 0.2
  ax.add_patch(
      patches.Circle((sum_x, _ROW), radius, facecolor="white",
                     edgecolor=_MUTED, linewidth=1.5)
  )
  ax.text(sum_x, _ROW, "+", ha="center", va="center", color=_TEXT,
          fontsize=13)
  _arrow(ax, (6.9 + width / 2, _ROW), (sum_x - radius, _ROW))

  pd_x, sim_x = 9.45, 11.2
  _box(ax, pd_x, _ROW, width, "Joint position\ncontrollers", _MUTED)
  _box(ax, sim_x, _ROW, 1.4, "MuJoCo\nUR5e, ball,\nhoop", _MUTED)
  _arrow(ax, (sum_x + radius, _ROW), (pd_x - width / 2, _ROW))
  _arrow(ax, (pd_x + width / 2, _ROW), (sim_x - 0.7, _ROW))

  policy_width = 2.6
  _box(
      ax, sum_x, _POLICY_ROW, policy_width,
      f"PPO policy, {hz} Hz\noffsets of up to ±{_RESIDUAL.value} rad\n"
      "on 4 joints",
      _ORANGE,
  )
  _arrow(ax, (sum_x, _POLICY_ROW + _HEIGHT / 2), (sum_x, _ROW - radius),
         _ORANGE)
  ax.plot([sim_x, sim_x], [_ROW - _HEIGHT / 2, _POLICY_ROW], color=_ORANGE,
          linewidth=1.5)
  _arrow(ax, (sim_x, _POLICY_ROW), (sum_x + policy_width / 2, _POLICY_ROW),
         _ORANGE)
  ax.text(
      (sim_x + sum_x + policy_width / 2) / 2, _POLICY_ROW - 0.12,
      "joint angles and\nvelocities, hoop\nposition and angle,\nwind, ball drag",
      ha="center", va="top", color=_MUTED, fontsize=9,
  )

  ax.text(0.1, _ROW + 0.72, "Physics baseline: planned once per shot",
          color=_BLUE, fontsize=11, fontweight="bold")
  ax.text(sum_x - policy_width / 2 - 0.2, _POLICY_ROW,
          "Learned residual:\ncorrects during the swing", ha="right",
          va="center", color=_ORANGE, fontsize=11, fontweight="bold")
  fig.savefig(_OUTPUT.value, facecolor="white", bbox_inches="tight")
  print(f"wrote {_OUTPUT.value}")


if __name__ == "__main__":
  app.run(main)
