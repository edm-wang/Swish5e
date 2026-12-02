# Swish5e handoff: trained policies and the "real world" evaluation

For Eric. This covers what is trained, how to run it, what the policy expects
at its inputs and outputs, and where a second "real" simulator would plug in.
The README has the full method and results; this file only has what you need
to start.

## What you are getting

- The repo at commit `66c16db` (`main` on GitHub).
- Two checkpoints, sent separately because `*.pt` is git-ignored. Put them at
  `runs/dr20_v2/model_1499.pt` and `runs/dr20_far/model_1499.pt`.

| Checkpoint | Hoop distance in training | Make rate at 2.03 m | Make rate at 3.6 m |
|---|---|---|---|
| `dr20_v2` | 1.5-2.5 m | 99.2% | 80.5% |
| `dr20_far` | 1.5-3.6 m | 97.4% | 91.4% |

Both: 1500 PPO iterations, one seed, arm gains randomized by ±20% per episode.
The calibrated baseline alone makes 17.9% and 8.2% at those two distances. Use
`dr20_far` unless you only care about short shots.

## Running a policy

```bash
git clone --recurse-submodules --shallow-submodules git@github.com:edm-wang/Swish5e.git
cd Swish5e
make setup      # CPU environment; needs uv and Python 3.12
make test

# Baseline, then each policy, on the same hoops (same --seed and --nworld).
.venv/bin/python scripts/evaluate.py --nworld=64 --seed=1
.venv/bin/python scripts/evaluate.py --nworld=64 --seed=1 \
    --checkpoint=runs/dr20_v2/model_1499.pt
.venv/bin/python scripts/evaluate.py --nworld=64 --seed=1 \
    --checkpoint=runs/dr20_far/model_1499.pt \
    --env_overrides='{"distance_range": [1.5, 3.6]}'

# Side-by-side clip, baseline on the left, at one fixed distance.
.venv/bin/python scripts/render_shot.py --checkpoint=runs/dr20_far/model_1499.pt \
    --env_overrides='{"distance_range": [3.24, 3.24]}' --output=compare.mp4
```

`--nworld=1` runs on plain MuJoCo. More than one world runs on MuJoCo Warp; so
far that has only been run on Babel (CPU and GPU nodes), not on a Mac.

The environment defaults are `dr20_v2`'s training setup, so it needs no
overrides. `dr20_far` needs the wider `distance_range`, otherwise hoops only
spawn out to 2.5 m.

## Where the settings live

| Setting | Value | File |
|---|---|---|
| Hoop distance from the robot base | 1.5-2.5 m (override `distance_range`) | `swish5e/tasks/shot/task.py` |
| Hoop bearing | ±30° | `task.py`, `resetters["shot"]` |
| Rim height | 0.9-1.5 m | `task.py`, `resetters["shot"]` |
| Arm gain randomization | ±20% on kp and kd (override `gain_randomization`) | `task.py` |
| Baseline speed gain | 1.04 (override `speed_scale`) | `task.py` |
| Extra release delay | 0 s (override `release_delay`) | `task.py` |
| Control / physics step | 0.02 s / 0.002 s | `task.py` |
| Ball | radius 0.04 m, mass 0.06 kg | `swish5e/objects.py` |
| Rim radius | 0.11 m | `swish5e/objects.py` |
| Robot base height, release pose | 0.5 m, `(-2.6, 0.5, -1.2)` | `swish5e/robots/ur5e/constant.py` |
| Network and PPO settings | MLP 256-128-64, observation normalization on | `swish5e/rl/registry.py` |

The four settings marked "override" can be changed from the command line with
`--env_overrides`. Everything else is a constant you edit in the file.

## What the policy sees and outputs

The policy is a residual: it does nothing useful without the baseline swing
running underneath it.

Each episode is one throw:

1. At reset, `ShotResetter` (`tasks/shot/reset.py`) places the hoop and asks
   the baseline (`baseline/throw_model.py`) for a pan angle and the release
   velocities of shoulder lift, elbow and wrist 1.
2. `ThrowDevice` (`tasks/shot/throw_device.py`) drives the arm along that
   swing: 0.2 s hold, 0.4 s swing, release at 0.6 s. It sends joint position
   targets to the position actuators every physics step.
3. The policy runs at 50 Hz and adds a position offset to the targets of the
   first four joints (shoulder pan, shoulder lift, elbow, wrist 1).

Observation, 21 numbers, in the order `task.py` lists them (check the order
against `policy_obs` there before you rely on it):

| Term | Size | Meaning |
|---|---|---|
| `hoop` | 3 | Rim centre relative to the robot base, metres |
| `joint_pos` | 6 | Arm joint angles, rad |
| `joint_vel` | 6 | Arm joint velocities, rad/s, multiplied by 0.1 |
| `phase` | 1 | Episode time divided by 2.4 s |
| `released` | 1 | 1 once the ball has left the cradle |
| `last_action` | 4 | The previous action |

Action: 4 numbers. They are multiplied by 0.3 and clipped to ±0.3 rad.

The observation normalizer is saved inside the checkpoint. Load the policy the
way `scripts/evaluate.py` does (build the runner, `runner.load`, then
`get_inference_policy`) and you get it for free. If you load the network some
other way you have to apply the normalizer yourself.

The critic also sees the ball's position relative to the rim and its velocity.
That only matters if you fine-tune: the "real" side would have to supply ball
state during training, though not when running the policy.

## For the "real world" evaluation

What your second simulator and ROS bridge have to provide for the policy to
run unchanged:

- The hoop position relative to the robot base, once per shot.
- Joint positions and velocities at 50 Hz.
- The time since the start of the shot, and whether the ball has been released.
- A way to send joint position targets. The policy's offsets are added to the
  baseline's targets, so the baseline trajectory has to run on your side too.
  `throw_model.swing` gives the nominal targets as a function of time, and
  `ThrowDevice.set_substep_commands` shows how they are combined (including a
  velocity feedforward term that leads the target by `kv / kp` times the
  planned joint velocity).
- A make/miss decision. Ours: the ball centre comes down through the rim plane
  within `rim radius - ball radius` of the rim centre. Miss distance is the
  horizontal offset at that crossing, or the closest approach if it never
  crosses.

Things in our simulator that a "real" one would not have, so you know where
the gap is:

- **The release is not physical.** The ball is pinned to the cradle site every
  physics step and let go at a fixed time with the cradle's velocity and no
  spin. There is no gripper or contact. A real release has timing error;
  `release_delay` is the existing knob for that.
- **Arm collisions are off.** The ball and hoop can pass through the arm.
- **No joint speed limit.** The swing reaches about 4.5 rad/s at the shoulder;
  a real UR5e allows about 3.1 rad/s. We have not tested with the limit
  enforced; expect shots to land short.
- **No sensor noise or delay.** Observations are exact and current.
- **Only actuator gains are randomized.** Ball mass, joint friction, release
  timing and air drag are all fixed.

Parameters that would make a reasonable "slightly different" sim, cheapest
first: a fixed gain offset instead of a random one (`gain_randomization` only
does random), a release delay of a few control steps, a different ball mass,
noise and one step of latency on the joint readings, air drag, and the joint
speed limit.

## Fine-tuning, if you get to it

`scripts/train.py` is Playground's RSL-RL entry point and takes
`--resume_path=<model_*.pt>`, `--env_overrides` and `--overrides`. Training
used 4096 worlds on one GPU for about 31 minutes; on Babel it goes through
`slurm/train.sbatch`, which resumes from the newest checkpoint in the run
directory. To fine-tune toward your sim, the simplest route is to add your
changed parameters as arguments of `ur5e_shot_env` in `task.py` and resume
from `dr20_far` with those overrides. The command `dr20_far` itself was
trained with is not recorded in the repo; it was `dr20_v2`'s setup with
`distance_range` widened to 1.5-3.6 m.

## Not done on our side

- One seed per run; PPO settings untuned.
- No interactive viewer demo. `render_shot.py` writes mp4 clips.
- Release speed is in every evaluation JSON but in no table or figure.
- The report and the 3-5 minute video.
