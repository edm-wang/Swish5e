# Swish5e

Learning basketball shots with a UR5e in MuJoCo. A physics baseline plans each
throw from projectile motion and the arm's Jacobian; a PPO policy learns a
residual on top of it to correct what the baseline does not model.

16-709 course project (Track 2).

## How a shot works

One episode is one throw at a hoop placed at a random distance, bearing and
height.

1. **Plan.** The baseline picks the shoulder pan angle that points the throw
   plane at the hoop, the release speed from drag-free projectile motion at a
   50° launch angle, and the release velocities of the shoulder lift, elbow and
   wrist 1 joints from the Jacobian at a fixed release pose.
2. **Swing.** The arm waits at a wind-up pose, accelerates uniformly through
   the release pose, and decelerates. The policy adds a joint-position residual
   (up to ±0.3 rad on four joints) to this trajectory at 50 Hz.
3. **Release.** The ball is held at the cradle until the release time, then
   flies with the cradle's velocity at that instant.
4. **Score.** A make is the ball coming down through the rim plane inside the
   rim. The reward is +10 for a make, minus the miss distance in metres.

The baseline alone lands about 0.2 m short, because the arm lags the planned
swing. A single fitted speed gain fixes that when the arm behaves as modelled,
so the task also randomizes the actuator gains each episode, which the
baseline cannot see. Correcting for that is what the policy has to learn.

## Layout

| Path | Contents |
|---|---|
| `swish5e/robots/ur5e/` | UR5e from Menagerie with a ball cradle; joint names and poses |
| `swish5e/objects.py` | Ball, hoop with net and stand, and the key on the floor |
| `swish5e/arena.py` | Court, lines, boards and seating (visual only) |
| `swish5e/baseline/` | Projectile motion, throw planning, nominal swing trajectory |
| `swish5e/tasks/shot/` | The task: throw device, observations and rewards, reset, config |
| `swish5e/rl/registry.py` | Registers `UR5eShot` with Playground; PPO settings |
| `scripts/` | `train.py`, `evaluate.py`, `calibrate_baseline.py` |
| `slurm/` | Babel job script |
| `tests/` | Unit tests (plain MuJoCo, no GPU) |
| `external/` | Reference repos as git submodules |

### Submodules

| Submodule | Used for |
|---|---|
| `external/mujoco_playground` | Environment framework (reaf-sim), MuJoCo Warp backend, RSL-RL training. Swish5e installs its dependencies from this repo's lockfile. |
| `external/mujoco_menagerie` | The UR5e model, loaded directly from here |
| `external/cleanrl` | Reference single-file PPO for the custom training code |
| `external/pycma` | Reference CMA-ES for the black-box comparison |

The task is written the way Playground's own tasks are (a function returning an
environment config, built from devices, reward terms and a resetter); see
`external/mujoco_playground/AGENTS.md` for that architecture.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
git clone --recurse-submodules --shallow-submodules <this repo>
cd Swish5e
make setup        # CPU: macOS or Linux without a GPU
make test
```

On a Linux GPU machine use `make setup-cu12` (NVIDIA driver below 580) or
`make setup-cu13` instead. `make setup` trims the Menagerie checkout to the
UR5e folder, since the full checkout is about 2 GB.

## Running

```bash
# The baseline alone: one shot on plain MuJoCo, or many on MuJoCo Warp.
.venv/bin/python scripts/evaluate.py --nworld=1
.venv/bin/python scripts/evaluate.py --nworld=64 --device=cuda:0

# A two-iteration training run on CPU, to check the pipeline.
.venv/bin/python scripts/train.py --device=cpu \
    --overrides='{"nworld": 8, "max_iterations": 2}'

# Full training (4096 worlds; needs a GPU).
.venv/bin/python scripts/train.py --logdir=runs/ur5e_shot
```

`train.py` is Playground's RSL-RL entry point, so it accepts the same flags
(`--overrides`, `--env_overrides`, `--resume_path`, `--seed`). Training on
Babel goes through `slurm/train.sbatch`.

## Results

Each episode scales the arm's position and damping gains by independent random
factors. The baseline plans with the nominal gains; the policy sees joint
positions and velocities during the swing and can react. Run `dr20_v2`: 1500
PPO iterations (31 minutes on one GPU) with gains randomized by ±20%, one seed.

| Gain randomization | Calibrated baseline | Residual PPO |
|---|---|---|
| none | 96.2% | 100.0% |
| ±10% | 31.0% | 100.0% |
| ±20% (training level) | 17.8% | 99.2% |
| ±30% | 11.5% | 90.1% |

Make rate over 1024 shots per cell at the same unseen hoop positions. Without
its fitted speed gain the baseline makes 0% even at nominal gains, landing
about 0.17 m short. Figures, the evaluation files and a side-by-side clip are
in `results/dr20_v2/`; `results/dr20_v1/` holds the first, 500-iteration run.

### By shooting distance

The court is drawn at the scale of the mini hoop, which puts the free-throw
line 2.03 m from the rim and the three-point line 3.24 m. Make rate over 1024
shots at each fixed distance, gains randomized by ±20%:

| Distance | Calibrated baseline | PPO trained on 1.5-2.5 m (`dr20_v2`) | PPO trained on 1.5-3.6 m (`dr20_far`) |
|---|---|---|---|
| 1.5 m | 21.9% | 99.6% | 98.7% |
| 2.03 m (free throw) | 17.9% | 99.2% | 97.4% |
| 2.5 m | 13.7% | 97.6% | 96.7% |
| 3.0 m | 11.1% | 93.3% | 95.3% |
| 3.24 m (three-point) | 9.3% | 89.1% | 94.1% |
| 3.6 m | 8.2% | 80.5% | 91.4% |

Both policies are one seed, 1500 iterations. `slurm/distances.sh` produces the
evaluation files and `distance.png` in each results directory. The arm's joint
speeds in these throws go well past a real UR5e's limit (see Simplifications).

![Make rate at each step](results/dr20_v2/summary.png)

![One shot at the same hoop: baseline and policy](results/dr20_v2/shot_strobe.png)

Figures in `results/dr20_v2/`:

| File | Shows | Drawn by |
|---|---|---|
| `summary.png` | Make rate at each step of the argument | `scripts/plot_results.py` |
| `robustness.png` | Make rate against gain randomization | `scripts/plot_results.py` |
| `miss_distance.png` | Mean miss distance against gain randomization | `scripts/plot_results.py` |
| `training_curve.png` | Make rate over PPO iterations | `scripts/plot_results.py` |
| `training_length.png` | The 500- and 1500-iteration runs together | `scripts/plot_results.py --compare=results/dr20_v1` |
| `shot_strobe.png` | Ball flight for one shot, both controllers | `scripts/strobe_figure.py` |

`docs/method.png` is the control diagram, drawn by `scripts/plot_method.py`.

To reproduce on Babel:

```bash
RUN_NAME=myrun sbatch slurm/train.sbatch --overrides='{"max_iterations": 1500}'
sbatch slurm/cpu.sbatch bash slurm/results.sh myrun
```

## Status

Working: the scene, the calibrated baseline, release and scoring, training and
evaluation on Babel, result figures and clips, and the unit tests.

Not done yet:

- One seed and untuned PPO settings; no repeat runs.
- The comparisons without the baseline (PPO from scratch, CMA-ES).
- `make setup-cu13` has not been run.

## Simplifications to revisit

- The release is scripted at a fixed time. Making it a policy action, or
  letting the ball leave a physical cradle by contact, would make the task
  richer.
- Arm collisions are off, so the ball and hoop can pass through the arm.
- The simulated UR5e has torque limits but no joint speed limit. The baseline
  swings the shoulder at about 4.5 rad/s; the real arm's limit is about
  3.1 rad/s.

## Next steps

1. Repeat the run over several seeds.
2. Replace RSL-RL's PPO with our own single-file implementation (curriculum
   over hoop positions, randomized ball mass and release timing).
3. Add the comparisons: PPO without the baseline, and CMA-ES over open-loop
   throw parameters.
