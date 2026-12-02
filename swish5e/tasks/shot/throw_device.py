"""Device that runs one throw per episode and scores it.

Every physics substep it
  * drives the arm along the baseline swing plus the policy's residual,
  * keeps the ball in the cradle until the release time, then lets it fly with
    the cradle's velocity at that instant, and
  * watches the ball until it comes down through the rim plane, lands, or the
    shot times out.
"""

from collections.abc import Mapping
from collections.abc import Sequence

from dm_env import specs
import numpy as np
from reaf.simulation.torch import device as device_base
from reaf.simulation.torch import simulator as simulator_module
import torch

from swish5e.baseline import throw_model


def _masked(
    target: torch.Tensor, env_mask: torch.Tensor | None, value: torch.Tensor
) -> None:
  """Writes `value` into the `env_mask` rows of `target` (all rows if None)."""
  value = torch.as_tensor(value, dtype=target.dtype, device=target.device)
  value = value.expand_as(target)
  if env_mask is None:
    target[:] = value
  else:
    mask = env_mask.reshape(-1, *([1] * (target.ndim - 1)))
    target[:] = torch.where(mask, value, target)


def _write_columns(
    field: torch.Tensor,
    columns: torch.Tensor | slice,
    env_mask: torch.Tensor | None,
    value: torch.Tensor,
) -> None:
  """Writes `value` into `columns` of the `env_mask` rows of a sim field."""
  current = field[:, columns]
  _masked(current, env_mask, value)
  field[:, columns] = current


class ThrowDevice(device_base.Device):
  """Scripted swing with a residual command, ball release, and shot scoring.

  Commands: `<name>/residual`, joint position offsets for the active joints.

  Measurements, each of shape (1,) unless noted:
    `<name>/phase`: Episode time as a fraction of `timeout`.
    `<name>/released`: 1 once the ball has left the cradle.
    `<name>/done`: 1 on the control step in which the shot was decided.
    `<name>/scored`: 1 if the ball came down through the rim.
    `<name>/miss_dist`: Distance from the rim centre when the ball crossed the
      rim plane, or its closest approach if it never did.
    `<name>/release_speed`: Ball speed at release.
    `<name>/residual`: (num_active,) the last residual command.
    `<name>/wind`: (3,) wind velocity for this shot.
    `<name>/drag`: Air drag on the ball for this shot, in 1/m: the drag
      deceleration is this times the squared speed through the air.
  """

  def __init__(
      self,
      name: str = "",
      *,
      joint_names: Sequence[str],
      actuator_names: Sequence[str],
      num_active: int,
      wrist_hold: Sequence[float],
      ball_joint: str,
      ball_radius: float,
      cradle_site: str,
      hoop_body: str,
      rim_radius: float,
      hold_time: float,
      swing_time: float,
      timeout: float,
      velocity_feedforward: bool = True,
      release_delay: float = 0.0,
  ):
    self._name = name
    self._joint_names = list(joint_names)
    self._actuator_names = list(actuator_names)
    self._num_active = num_active
    self._wrist_hold_values = list(wrist_hold)
    self._ball_joint = ball_joint
    self._ball_radius = ball_radius
    self._cradle_site = cradle_site
    self._hoop_body = hoop_body
    self._rim_radius = rim_radius
    self._hold_time = hold_time
    self._swing_time = swing_time
    self._timeout = timeout
    self._velocity_feedforward = velocity_feedforward
    # Calibration: release this long after the nominal release time.
    self._release_delay = release_delay

  @property
  def name(self) -> str:
    return self._name

  @property
  def release_time(self) -> float:
    return self._hold_time + self._swing_time + self._release_delay

  def initialize(self, simulator: simulator_module.Simulator) -> None:
    mj_model = simulator.mj_model
    data = simulator.data
    self._data = data
    device, dtype = data.qpos.device, data.qpos.dtype
    nworld = data.qpos.shape[0]
    self._dt = float(mj_model.opt.timestep)

    joints = [mj_model.joint(n) for n in self._joint_names]
    actuators = [mj_model.actuator(n) for n in self._actuator_names]
    self._qpos_ids = torch.tensor(
        [int(j.qposadr[0]) for j in joints], device=device
    )
    self._qvel_ids = torch.tensor(
        [int(j.dofadr[0]) for j in joints], device=device
    )
    self._ctrl_ids = torch.tensor([a.id for a in actuators], device=device)
    # Position actuators apply kp * (ctrl - q) - kv * qdot. Leading the target
    # by (kv / kp) * qdot_desired cancels the damping term along the swing.
    self._damping_ratio = torch.tensor(
        [-a.biasprm[2] / a.gainprm[0] for a in actuators],
        dtype=dtype,
        device=device,
    )[: self._num_active]
    self._wrist_hold = torch.tensor(
        self._wrist_hold_values, dtype=dtype, device=device
    )

    ball = mj_model.joint(self._ball_joint)
    self._ball_qpos = int(ball.qposadr[0])
    self._ball_qvel = int(ball.dofadr[0])
    self._site_id = mj_model.site(self._cradle_site).id
    self._mocap_id = int(mj_model.body_mocapid[mj_model.body(self._hoop_body).id])

    def zeros(*shape: int, dtype: torch.dtype = dtype) -> torch.Tensor:
      return torch.zeros((nworld, *shape), dtype=dtype, device=device)

    self._time = zeros()
    self._pan = zeros()
    self._release_pose = zeros(3)
    self._release_vel = zeros(3)
    self._residual = zeros(self._num_active)
    self._prev_site = zeros(3)
    self._prev_height = zeros()
    self._released = zeros(dtype=torch.bool)
    self._decided = zeros(dtype=torch.bool)
    self._done_pending = zeros(dtype=torch.bool)
    self._done = zeros(dtype=torch.bool)
    self._scored = zeros(dtype=torch.bool)
    self._miss_dist = zeros()
    self._closest = zeros()
    self._release_speed = zeros()
    # Air: zero until the resetter calls set_air, which leaves a vacuum.
    self._wind = zeros(3)
    self._drag = zeros()

  # ---------------------------------------------------------------------------
  # Reset
  # ---------------------------------------------------------------------------

  def reset(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    del simulator
    for state in (
        self._time,
        self._residual,
        self._miss_dist,
        self._release_speed,
    ):
      _masked(state, env_mask, 0.0)
    for flag in (
        self._released,
        self._decided,
        self._done_pending,
        self._done,
        self._scored,
    ):
      _masked(flag, env_mask, False)
    _masked(self._closest, env_mask, torch.inf)

  def set_plan(
      self,
      env_mask: torch.Tensor | None,
      pan: torch.Tensor,
      release_pose: torch.Tensor,
      release_vel: torch.Tensor,
  ) -> None:
    """Sets the nominal throw and puts the arm at rest in its wind-up pose."""
    _masked(self._pan, env_mask, pan)
    _masked(self._release_pose, env_mask, release_pose)
    _masked(self._release_vel, env_mask, release_vel)
    target, _ = self._nominal()
    data = self._data
    _write_columns(data.qpos, self._qpos_ids, env_mask, target)
    _write_columns(data.qvel, self._qvel_ids, env_mask, torch.zeros_like(target))
    _write_columns(data.ctrl, self._ctrl_ids, env_mask, target)

  def set_air(
      self,
      env_mask: torch.Tensor | None,
      wind: torch.Tensor,
      drag: torch.Tensor,
  ) -> None:
    """Sets the wind velocity and the ball's drag (1/m) for the next shot."""
    _masked(self._wind, env_mask, wind)
    _masked(self._drag, env_mask, drag)

  def on_begin_stepping(
      self,
      simulator: simulator_module.Simulator,
      env_mask: torch.Tensor | None = None,
  ) -> None:
    site = simulator.data.site_xpos[:, self._site_id]
    _masked(self._prev_site, env_mask, site)
    _masked(self._prev_height, env_mask, site[:, 2])
    self._hold_ball(simulator, site, torch.zeros_like(site), env_mask)

  # ---------------------------------------------------------------------------
  # Stepping
  # ---------------------------------------------------------------------------

  def substep_commands_spec(self) -> Mapping[str, specs.Array]:
    return {
        f"{self._name}/residual": specs.Array(
            shape=(self._num_active,), dtype=np.float32
        )
    }

  def set_substep_commands(
      self,
      simulator: simulator_module.Simulator,
      consumed_substep_commands: Mapping[str, torch.Tensor],
  ) -> None:
    ctrl = simulator.data.ctrl
    residual = consumed_substep_commands[f"{self._name}/residual"]
    self._residual[:] = residual.to(self._residual.dtype)
    target, velocity = self._nominal()
    active = target[:, : self._num_active] + self._residual
    if self._velocity_feedforward:
      active = active + self._damping_ratio * velocity[:, : self._num_active]
    target = torch.cat([active, target[:, self._num_active :]], dim=-1)
    ctrl[:, self._ctrl_ids] = target.to(ctrl.dtype)

  def on_substep(self, simulator: simulator_module.Simulator) -> None:
    data = simulator.data
    self._time += self._dt

    # Hold the ball in the cradle, and release it with the cradle's velocity.
    site = data.site_xpos[:, self._site_id]
    velocity = (site - self._prev_site) / self._dt
    holding = ~self._released
    self._hold_ball(simulator, site, velocity, holding)
    releasing = holding & (self._time >= self.release_time)
    self._release_speed[:] = torch.where(
        releasing, torch.linalg.norm(velocity, dim=-1), self._release_speed
    )
    self._released |= releasing

    # Air drag on the free ball: quadratic in its speed through the air.
    ball_vel = data.qvel[:, self._ball_qvel : self._ball_qvel + 3]
    through_air = ball_vel - self._wind.to(ball_vel.dtype)
    speed = torch.linalg.norm(through_air, dim=-1, keepdim=True)
    push = -self._drag.unsqueeze(-1).to(ball_vel.dtype) * speed * through_air
    free = (self._released & ~releasing).unsqueeze(-1)
    data.qvel[:, self._ball_qvel : self._ball_qvel + 3] = torch.where(
        free, ball_vel + push * self._dt, ball_vel
    )

    # Follow the ball until the shot is decided.
    ball = data.qpos[:, self._ball_qpos : self._ball_qpos + 3]
    rim = data.mocap_pos[:, self._mocap_id]
    flying = self._released & ~self._decided
    self._closest[:] = torch.where(
        flying,
        torch.minimum(self._closest, torch.linalg.norm(ball - rim, dim=-1)),
        self._closest,
    )
    height = ball[:, 2]
    crossed = flying & (self._prev_height > rim[:, 2]) & (height <= rim[:, 2])
    landed = flying & (height < self._ball_radius + 0.01)
    timed_out = ~self._decided & (self._time >= self._timeout)
    decided = crossed | landed | timed_out

    offset = torch.linalg.norm(ball[:, :2] - rim[:, :2], dim=-1)
    inside = offset < self._rim_radius - self._ball_radius
    self._scored[:] = torch.where(decided, crossed & inside, self._scored)
    closest = torch.where(self._released, self._closest, offset)
    self._miss_dist[:] = torch.where(
        decided, torch.where(crossed, offset, closest), self._miss_dist
    )
    self._decided |= decided
    self._done_pending |= decided

    self._prev_site[:] = site
    self._prev_height[:] = height

  def on_step(self, simulator: simulator_module.Simulator) -> None:
    del simulator
    self._done[:] = self._done_pending
    self._done_pending[:] = False

  # ---------------------------------------------------------------------------
  # Measurements
  # ---------------------------------------------------------------------------

  def substep_measurements_spec(self) -> Mapping[str, specs.Array]:
    scalar = specs.Array(shape=(1,), dtype=np.float32)
    keys = ("phase", "released", "done", "scored", "miss_dist", "release_speed")
    spec = {f"{self._name}/{key}": scalar for key in keys}
    spec[f"{self._name}/residual"] = specs.Array(
        shape=(self._num_active,), dtype=np.float32
    )
    spec[f"{self._name}/wind"] = specs.Array(shape=(3,), dtype=np.float32)
    spec[f"{self._name}/drag"] = scalar
    return spec

  def get_measurements(
      self, simulator: simulator_module.Simulator
  ) -> Mapping[str, torch.Tensor]:
    del simulator
    dtype = self._time.dtype
    values = {
        "phase": self._time / self._timeout,
        "released": self._released.to(dtype),
        "done": self._done.to(dtype),
        "scored": self._scored.to(dtype),
        "miss_dist": self._miss_dist,
        "release_speed": self._release_speed,
    }
    result = {f"{self._name}/{k}": v.unsqueeze(-1) for k, v in values.items()}
    result[f"{self._name}/residual"] = self._residual
    result[f"{self._name}/wind"] = self._wind
    result[f"{self._name}/drag"] = self._drag.unsqueeze(-1)
    return result

  # ---------------------------------------------------------------------------
  # Helpers
  # ---------------------------------------------------------------------------

  def _nominal(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Baseline joint targets and velocities for all joints at the current time."""
    pos, vel = throw_model.swing(
        self._time,
        self._release_pose,
        self._release_vel,
        self._hold_time,
        self._swing_time,
    )
    nworld = pos.shape[0]
    wrist = self._wrist_hold.expand(nworld, -1)
    target = torch.cat([self._pan.unsqueeze(-1), pos, wrist], dim=-1)
    velocity = torch.cat(
        [torch.zeros_like(self._pan).unsqueeze(-1), vel, torch.zeros_like(wrist)],
        dim=-1,
    )
    return target, velocity

  def _hold_ball(
      self,
      simulator: simulator_module.Simulator,
      position: torch.Tensor,
      velocity: torch.Tensor,
      env_mask: torch.Tensor | None,
  ) -> None:
    """Puts the ball at `position` moving at `velocity`, without spin."""
    data = simulator.data
    pos_columns = slice(self._ball_qpos, self._ball_qpos + 3)
    vel_columns = slice(self._ball_qvel, self._ball_qvel + 6)
    spin = torch.zeros_like(velocity)
    _write_columns(data.qpos, pos_columns, env_mask, position)
    _write_columns(
        data.qvel, vel_columns, env_mask, torch.cat([velocity, spin], dim=-1)
    )
