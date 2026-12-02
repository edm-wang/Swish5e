# Swish5e handoff

For Eric. The first part is the update of 2 December: what changed since the
first handoff (commit `66c16db`, the `dr20_v2` and `dr20_far` checkpoints),
and what you need for the slides, the video and the live demo. The first
handoff follows below it, unchanged, because its description of the policy's
interface and of the "real world" evaluation still applies.

# Update, 2 December

## The short version

- The task is now much harder: the robot shoots from **anywhere on the half
  court**, with **air drag, wind, a ball of varying weight**, varying rim
  height and varying motor gains.
- On that setting the scripted physics baseline makes **5.5%** of shots and
  the baseline plus the residual PPO policy makes **93.7%** (2,048 held-out
  shots, one training seed).
- The trained weights are in the repo, with a script for the live demo.
- A draft deck with the videos embedded is in `share/`.

## Get set up

```bash
git pull
make setup          # once; installs into .venv (CPU is enough for the demo)
```

## Live demo

```bash
.venv/bin/mjpython scripts/demo.py     # macOS
.venv/bin/python scripts/demo.py       # Linux
```

An interactive MuJoCo window opens. Each shot is played twice under identical
conditions (same spot, rim height, wind, ball and motor gains): first the
scripted baseline, then the baseline plus the policy. The terminal prints the
distance, rim height, wind and make or miss. Close the window to stop.

| Flag | What it does |
|---|---|
| `--speed=0.6` | Playback speed (default 0.6; 1.0 is real time) |
| `--policy_only` | Skip the baseline run of each shot |
| `--seed=N` | Start from a different shot; shots are seeds N, N+1, ... |
| `--shots=N` | Stop after N shots |
| `--headless` | No window, just the printed results; use it to check a setup |

With the default seed, shots 0 to 7 go: baseline 0 of 8, policy 7 of 8 (the
policy misses shot 5, a 5.6 m shot in a 2.8 m/s wind). Run it once before the
talk and pick a `--seed` you like.

Tested on macOS: the headless run, and one shot in the viewer. The camera
framing in the viewer has not been tuned by eye; drag with the mouse to
adjust.

## Weights

`checkpoints/dr20_hard.pt` is the policy for the hard setting (run
`dr20_hard`, iteration 2,999). It only works with the environment arguments
it was trained with, which `scripts/demo.py` uses by default:

```json
{"half_court": true, "air": true, "wind_speed": 3.0,
 "ball_weight_variation": 0.3, "residual_scale": 0.5}
```

Pass the same JSON as `--env_overrides` to `scripts/evaluate.py`,
`scripts/render_shot.py` and `scripts/render_training.py`, with
`--checkpoint=checkpoints/dr20_hard.pt`. The earlier policies (`dr20_v2`,
`dr20_far`) were sent separately with the first handoff and take the
arguments described there.

## What changed in the task

All of this is in `swish5e/tasks/shot/` and is off by default, so the earlier
runs still reproduce.

| Argument | What it does |
|---|---|
| `distance_range` | Range of straight-on shooting distances (earlier runs) |
| `approach_range` | Turns the hoop away from facing the robot, for angled shots |
| `half_court` | Puts the robot uniformly anywhere on the half court in front of the rim: 1 m to about 7 m away, up to 90° off straight on |
| `air` | Air drag on the ball, which the baseline's projectile model ignores |
| `wind_speed` | Horizontal wind in a random direction, up to this speed |
| `ball_weight_variation` | Ball weight ± this fraction; it changes how much the air slows the ball |
| `residual_scale` | Largest joint offset the policy can add (0.3 rad before, 0.5 rad for the hard run) |

The policy still adds a correction to the scripted swing on four joints at
50 Hz. With `half_court` or `approach_range` it also observes the shot angle,
and with `air` it observes the wind and the ball's drag.

The scene also gained a net, backboard markings, a hoop stand and a half
court drawn to the mini hoop's scale (0.48 of FIBA: free-throw line 2.03 m
and three-point line 3.24 m from the rim). These are visual only.

## What the new policy sees and outputs

Observation, 27 numbers: the 21 of the first handoff in the same order, then

| Term | Size | Meaning |
|---|---|---|
| `approach` | 2 | Sine and cosine of the angle the hoop is turned from facing the robot |
| `wind` | 3 | Wind velocity in the world frame, m/s (the third is always 0) |
| `drag` | 1 | The ball's drag divided by the nominal ball's (1.0 for the nominal ball) |

Action: still 4 numbers, now multiplied by 0.5 and clipped to ±0.5 rad.

For the "real world" evaluation this means your side also has to supply the
hoop's orientation, a wind estimate and the ball's drag (or weight) for this
policy. The older `dr20_far` policy needs none of them.

## Results on the hard setting

Run `dr20_hard`: 3,000 PPO iterations, 4,096 parallel environments, about 70
minutes on one GPU. Files are in `results/dr20_hard/`.

| | Baseline | Policy |
|---|---|---|
| Whole training distribution (2,048 shots) | 5.5% | 93.7% |
| Free-throw distance, 2.03 m | 8% | 99% |
| Three-point distance, 3.24 m | 4% | 98% |
| 5.5 m | 2% | 85% |
| 7 m, near the halfway line | 1% | 58% |
| Straight on | 6% | 96% |
| ±60° | 4% | 92 to 94% |
| ±90°, level with the backboard | 4% | 78 to 85% |

The by-distance and by-angle rows are 1,024 shots each. The policy is weakest
beyond about 5.5 m and in the corners.

## What is in `share/`

| File | What it is |
|---|---|
| `Ball_revised.pptx` | The shared deck (19 slides): our slides 1-12 and 19 rebuilt with less text by `scripts/restyle_deck.py`, including a new slide 3 on the baseline alone; your Gazebo slides are now 13-18, kept, with typos and page numbers fixed |
| `slides/` | The title-free figures used on those slides, drawn by `scripts/plot_slides.py` |
| `video_training_policy.mp4` | 48 courts with the trained policy, camera pulling back (embedded in the deck) |
| `video_training_exploration.mp4` | The same grid with exploration noise, as at the start of training |
| `video_baseline_vs_policy.mp4` | Baseline and policy side by side on six shots (embedded in the deck) |
| `01_method.png` | Control diagram |
| `02_training_variations.png` | What varies from shot to shot |
| `03_training_curve.png` | Make rate over training |
| `04_court_map.png` | Make rate by where the robot stands |
| `05_make_rate_by_distance.png`, `06_make_rate_by_angle.png` | Make rate by distance and by angle |

The figures and clips of the earlier straight-on setting were removed from
`share/` on 2 December; their data and figures are still in `results/dr20_v1`,
`results/dr20_v2` and `results/dr20_far`.

About the deck:
- The videos are not embedded; the deck lives in Google Slides, so insert
  them there (slides 6 and 11).
- Slides 13-18 use the earlier `dr20_far` policy; slide 13 now says so.
- Slide 17 has three sets of numbers (the table, the bars, and the notes)
  that do not obviously agree; worth a check.
- Speaker notes still hold the exact numbers taken off the slides.

## Still running

Two comparison runs on the half court, to show what each effect costs:
`dr20_court_v2` (no air) and `dr20_air_v2` (drag only, no wind or weight
change). They are training on Babel. Their numbers are not in the deck yet.

## Things to know

- Simulation only. The swing needs joint speeds of roughly 5 to 6 rad/s at
  medium range, above a real UR5e's limit of about 3.1 rad/s.
- The policy is told the wind and the ball's drag. A real system would have
  to measure or estimate them.
- One training seed per result.
- Ball size is not varied. Ball weight only acts through air drag; the bounce
  off the rim is unchanged.
- A training job that is preempted on Babel and resumes from its checkpoint
  loses most of its make rate and trains for 3,000 more iterations instead of
  finishing. The cause is not found. Use a pool that is not preempted, or a
  fresh run name.

## Useful commands

```bash
# Evaluate the weights on 64 shots, baseline first.
.venv/bin/python scripts/evaluate.py --nworld=64 \
    --env_overrides='{"half_court": true, "air": true, "wind_speed": 3.0, "ball_weight_variation": 0.3, "residual_scale": 0.5}'
.venv/bin/python scripts/evaluate.py --nworld=64 \
    --checkpoint=checkpoints/dr20_hard.pt \
    --env_overrides='{"half_court": true, "air": true, "wind_speed": 3.0, "ball_weight_variation": 0.3, "residual_scale": 0.5}'

# Redraw the figures of what varies and the court map.
.venv/bin/python scripts/plot_variations.py --output=results/dr20_hard \
    --shots=results/dr20_hard
```

# First handoff, 1 December

Kept as written. Three things in it are now out of date:

- "No interactive viewer demo": there is one now, `scripts/demo.py` (above).
- "Only actuator gains are randomized ... air drag [is] fixed": air drag,
  wind and ball weight can now be turned on (above).
- Multi-world runs on a Mac: `scripts/evaluate.py` with a handful of worlds
  runs on MuJoCo Warp on a Mac's CPU.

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
