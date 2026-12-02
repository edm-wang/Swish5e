# Swish5e

Learning basketball shots with a UR5e in MuJoCo. A physics baseline plans each
throw from projectile motion and the arm's Jacobian; a PPO policy learns a
residual on top of it to correct what the baseline does not model.

16-709 course project (Track 2).

## How a shot works

One episode is one throw. The robot stands at a random spot on the half court
in front of the hoop, and the rim height, the wind, the ball's weight and the
arm's motor gains change from shot to shot.

1. **Plan.** The baseline picks the shoulder pan angle that points the throw
   plane at the hoop, the release speed from drag-free projectile motion at a
   50° launch angle, and the release velocities of the shoulder lift, elbow and
   wrist 1 joints from the Jacobian at a fixed release pose.
2. **Swing.** The arm waits at a wind-up pose, accelerates uniformly through
   the release pose, and decelerates. The policy adds a joint-position residual
   (up to ±0.5 rad on four joints) to this trajectory at 50 Hz.
3. **Release.** The ball is held at the cradle until the release time, then
   flies with the cradle's velocity at that instant.
4. **Score.** A make is the ball coming down through the rim plane inside the
   rim. The reward is +10 for a make, minus the miss distance in metres.

The baseline alone lands about 0.2 m short, because the arm lags the planned
swing. A single fitted speed gain fixes that when the arm behaves as modelled
and there is no air. The task then adds what the baseline does not model: air
drag, wind, a ball of varying weight, and randomized actuator gains.
Correcting for those is what the policy has to learn.

## Layout

| Path | Contents |
|---|---|
| `swish5e/robots/ur5e/` | UR5e from Menagerie with a ball cradle; joint names and poses |
| `swish5e/objects.py` | Ball, hoop with net and stand, and the key on the floor |
| `swish5e/arena.py` | Court, lines, boards and seating (visual only) |
| `swish5e/baseline/` | Projectile motion, throw planning, nominal swing trajectory |
| `swish5e/tasks/shot/` | The task: throw device, observations and rewards, reset, config |
| `swish5e/rl/registry.py` | Registers `UR5eShot` with Playground; PPO settings |
| `scripts/` | Training, evaluation, the live demo, clips and figures |
| `slurm/` | Babel job scripts |
| `checkpoints/` | Trained weights for the demo |
| `share/` | Figures, videos and a draft deck for the presentation |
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

Run `dr20_hard`: 3000 PPO iterations with 4096 parallel environments, about 70
minutes on one GPU, one seed. Every shot draws:

| What varies | Range |
|---|---|
| Robot position | Anywhere on the half court in front of the rim: 1 m to about 7 m away, up to 90° off straight on |
| Rim height | 0.9 to 1.5 m |
| Air | Drag on every shot, and a horizontal wind up to 3 m/s in a random direction |
| Ball weight | ±30%, which changes how much the air slows it |
| Motor gains | Position and damping gain of each joint, ±20% |

The policy observes the hoop position and angle, the joint positions and
velocities, the phase of the swing, the wind and the ball's drag. It does not
observe the motor gains.

| | Calibrated baseline | Residual PPO |
|---|---|---|
| Whole training distribution (2048 shots) | 5.5% | 93.7% |
| 2.03 m (free throw) | 8% | 99% |
| 3.24 m (three-point) | 4% | 98% |
| 4.75 m | 2% | 93% |
| 5.5 m | 2% | 85% |
| 7.0 m (near the halfway line) | 1% | 58% |
| Straight on | 6% | 96% |
| ±60° | 4% | 92 to 94% |
| ±90° (level with the backboard) | 4% | 78 to 85% |

The rows by distance and by angle are 1024 shots each, at unseen positions.
The court is drawn at the scale of the mini hoop (0.48 of FIBA size), which
puts the free-throw line 2.03 m and the three-point line 3.24 m from the rim.

### The baseline alone

The baseline by itself, 2048 shots per row, robot anywhere on the half court
(`results/baseline_ablation/`, produced by `slurm/baseline_ablation.sh`):

| Condition | Make rate | Median miss |
|---|---|---|
| Ideal: no air, nominal motor gains | 75.4% | 0.05 m |
| Motor gains ±10% | 13.4% | |
| Motor gains ±20% | 7.1% | 0.71 m |
| Air drag | 14.1% | 0.31 m |
| Air drag and wind up to 3 m/s | 14.4% | 0.33 m |
| Air drag, wind and ball weight ±30% | 13.6% | |
| Everything together | 5.9% | 0.68 m |

In ideal conditions it makes every shot inside 2 m and 61 to 74% beyond 3 m.
With air drag it still makes 89% inside 2 m and none beyond, because every
longer shot lands short. It plans once and has no feedback, so it cannot
react to any of these.

![What varies from shot to shot](share/02_training_variations.png)

![Make rate by where the robot stands](share/04_court_map.png)

![Make rate over training](share/03_training_curve.png)

The evaluation files, per-shot records and figures are in
`results/dr20_hard/`. The figures and videos for the presentation are in
`share/`, and `HANDOFF.md` describes them.

| Figure | Drawn by |
|---|---|
| `01_method.png` | `scripts/plot_method.py` |
| `02_training_variations.png`, `04_court_map.png` | `scripts/plot_variations.py` |
| `03_training_curve.png`, `05_make_rate_by_distance.png`, `06_make_rate_by_angle.png` | `scripts/plot_results.py` |
| `video_training_*.mp4` | `scripts/render_training.py` |
| `video_baseline_vs_policy.mp4` | `scripts/render_shot.py` |

### Live demo

```bash
.venv/bin/mjpython scripts/demo.py     # macOS; use .venv/bin/python on Linux
```

Each shot is played twice under identical conditions, the baseline and then
the policy, using the weights in `checkpoints/dr20_hard.pt`.

### Reproducing on Babel

```bash
E='{"half_court": true, "air": true, "wind_speed": 3.0, "ball_weight_variation": 0.3, "residual_scale": 0.5}'
RUN_NAME=myrun EVAL_ENV_OVERRIDES="$E" sbatch slurm/train.sbatch \
    --overrides='{"max_iterations": 3000}' --env_overrides="$E"
```

`slurm/angles.sh` then evaluates by angle and by distance, and
`slurm/court_map.sh` records every shot for the court map.

### Earlier, easier settings

The first experiments used straight-on shots with only the motor gains
randomized. With gains at ±20% the baseline made 17.8% and the policy 99.2%
from 1.5 to 2.5 m (`dr20_v2`), and a policy trained out to 3.6 m made 91.4%
there (`dr20_far`). The policy was close to perfect, which is why the task
was made harder. Those results are in `results/dr20_v1`, `results/dr20_v2`
and `results/dr20_far`.

## Status

Working: the scene, the calibrated baseline, release and scoring, the
half-court task with air and wind, training and evaluation on Babel, the live
demo, result figures and clips, and the unit tests.

Not done yet:

- One seed and untuned PPO settings; no repeat runs.
- The two ablations of the hard setting (no air; drag only).
- A training job that is preempted and resumes from its checkpoint loses most
  of its make rate; the cause is not found.
- The comparisons without the baseline (PPO from scratch, CMA-ES).
- `make setup-cu13` has not been run.

## Simplifications to revisit

- The release is scripted at a fixed time. Making it a policy action, or
  letting the ball leave a physical cradle by contact, would make the task
  richer.
- Arm collisions are off, so the ball and hoop can pass through the arm.
- The simulated UR5e has torque limits but no joint speed limit. The baseline
  swings the shoulder at about 4.5 rad/s for a short shot and faster for long
  ones; the real arm's limit is about 3.1 rad/s.
- The policy is told the wind and the ball's drag; a real system would have
  to measure or estimate them.
- Ball size is fixed, and ball weight only acts through air drag.

## Next steps

1. Repeat the run over several seeds.
2. Replace RSL-RL's PPO with our own single-file implementation (curriculum
   over court positions, randomized release timing).
3. Add the comparisons: PPO without the baseline, and CMA-ES over open-loop
   throw parameters.
