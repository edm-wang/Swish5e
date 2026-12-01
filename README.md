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

The baseline on its own releases at about the planned speed but misses by
roughly 0.2 m, because it ignores actuator lag and torque limits. That gap is
what the policy has to learn.

## Layout

| Path | Contents |
|---|---|
| `swish5e/robots/ur5e/` | UR5e from Menagerie with a ball cradle; joint names and poses |
| `swish5e/objects.py` | Ball and hoop |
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

## Status

Working: the scene, the baseline throw, release and scoring, the unit tests,
and a short PPO run on both the plain MuJoCo and MuJoCo Warp backends (CPU).

Not done yet:

- No full training run; the PPO settings and reward weights are untuned.
- `slurm/train.sbatch` and the CUDA setup targets have not been run.
- Playing back or rendering a trained policy.

## Simplifications to revisit

- The release is scripted at a fixed time. Making it a policy action, or
  letting the ball leave a physical cradle by contact, would make the task
  richer.
- Arm collisions are off, so the ball and hoop can pass through the arm.
- The simulated UR5e has torque limits but no joint speed limit. The baseline
  swings the shoulder at about 4.5 rad/s; the real arm's limit is about
  3.1 rad/s.

## Next steps

1. Train on Babel and compare make rate against the baseline on held-out hoop
   positions.
2. Replace RSL-RL's PPO with our own single-file implementation (curriculum
   over hoop positions, randomized ball mass and release timing).
3. Add the comparisons: PPO without the baseline, and CMA-ES over open-loop
   throw parameters.
