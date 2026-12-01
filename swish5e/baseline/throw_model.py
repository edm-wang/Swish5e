"""The physics baseline: aim with the pan joint, throw with a planar swing.

`ThrowModel` turns a hoop position into a pan angle and release joint
velocities, using projectile motion for the release speed and the arm's
Jacobian at the release pose to map that velocity to the three throwing joints.
It knows nothing about actuator lag or torque limits; the learned residual is
there to make up for that.
"""

import dataclasses
import functools
import math

import mujoco
import numpy as np
import torch

from swish5e.baseline import projectile
from swish5e.robots.ur5e import constant
from swish5e.robots.ur5e import scene


@dataclasses.dataclass(frozen=True)
class ThrowModel:
  """Geometry of the release pose with the pan joint at zero, in the base frame.

  Attributes:
    release_pose: (shoulder_lift, elbow, wrist_1) at release.
    forward: Distance of the ball from the pan axis along the throw direction.
    lateral: Sideways offset of the throw plane from the pan axis.
    height: Height of the ball above the robot base.
    normal_angle: Heading of the throw plane's normal when pan is zero.
    jac_pinv: 3x2 map from (forward, up) ball velocity to joint velocities.
  """

  release_pose: tuple[float, float, float]
  forward: float
  lateral: float
  height: float
  normal_angle: float
  jac_pinv: tuple[tuple[float, float], ...]

  def plan(
      self, hoop: torch.Tensor, launch_angle: float
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plans a throw at each hoop.

    Args:
      hoop: (n, 3) rim centres relative to the robot base.
      launch_angle: Launch angle above horizontal, in radians.

    Returns:
      pan: (n,) shoulder pan angles.
      joint_vel: (n, 3) release velocities of the three throwing joints.
      speed: (n,) ball release speeds.
    """
    dist_xy = torch.linalg.norm(hoop[:, :2], dim=-1)
    bearing = torch.atan2(hoop[:, 1], hoop[:, 0])
    # Rotate the throw plane (offset `lateral` from the pan axis) onto the hoop.
    phi = torch.acos((self.lateral / dist_xy).clamp(-1.0, 1.0))
    pan = bearing - self.normal_angle + phi
    pan = torch.remainder(pan + math.pi, 2.0 * math.pi) - math.pi
    distance = (dist_xy**2 - self.lateral**2).clamp_min(0.0).sqrt()
    distance = distance - self.forward
    speed = projectile.release_speed(
        distance, hoop[:, 2] - self.height, launch_angle
    )
    velocity = torch.stack(
        [speed * math.cos(launch_angle), speed * math.sin(launch_angle)], dim=-1
    )
    jac_pinv = torch.tensor(
        self.jac_pinv, dtype=hoop.dtype, device=hoop.device
    )
    return pan, velocity @ jac_pinv.T, speed


@functools.cache
def ur5e_throw_model() -> ThrowModel:
  """Builds the `ThrowModel` for the UR5e at `constant.RELEASE_POSE`."""
  model = scene.ur5e().compile()
  data = mujoco.MjData(model)
  qpos = (0.0, *constant.RELEASE_POSE, *constant.WRIST_HOLD)
  for name, value in zip(constant.JOINTS, qpos):
    data.joint(name).qpos = value
  mujoco.mj_forward(model, data)

  site_id = model.site(constant.CRADLE_SITE).id
  jacp = np.zeros((3, model.nv))
  mujoco.mj_jacSite(model, data, jacp, None, site_id)
  dofs = [model.joint(name).dofadr[0] for name in constant.JOINTS[1:4]]
  jac = jacp[:, dofs]  # Ball velocity per unit (lift, elbow, wrist_1) rate.

  # The three columns span a vertical plane. Its horizontal direction is the
  # throw direction; pick the sign that swings the shoulder lift joint forward.
  horizontal = jac[:2, np.argmax(np.linalg.norm(jac[:2], axis=0))]
  forward_dir = horizontal / np.linalg.norm(horizontal)
  if forward_dir @ jac[:2, 0] < 0:
    forward_dir = -forward_dir
  normal = np.array([-forward_dir[1], forward_dir[0]])

  pos = data.site_xpos[site_id]
  planar_jac = np.stack([forward_dir @ jac[:2], jac[2]])
  return ThrowModel(
      release_pose=constant.RELEASE_POSE,
      forward=float(pos[:2] @ forward_dir),
      lateral=float(pos[:2] @ normal),
      height=float(pos[2]),
      normal_angle=float(np.arctan2(normal[1], normal[0])),
      jac_pinv=tuple(map(tuple, np.linalg.pinv(planar_jac).tolist())),
  )


def swing(
    t: torch.Tensor,
    release_pose: torch.Tensor,
    release_vel: torch.Tensor,
    hold_time: float,
    swing_time: float,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Joint positions and velocities of the nominal swing at time `t`.

  The joints wait at the wind-up pose for `hold_time`, accelerate uniformly to
  reach `release_pose` with `release_vel` after a further `swing_time`, then
  decelerate at the same rate and stop.

  Args:
    t: (n,) time since the start of the episode.
    release_pose: (n, 3) joint positions at release.
    release_vel: (n, 3) joint velocities at release.
    hold_time: Time spent at the wind-up pose before swinging.
    swing_time: Duration of the acceleration (and of the deceleration).

  Returns:
    (n, 3) joint positions and (n, 3) joint velocities.
  """
  tau = (t - hold_time).clamp(0.0, 2.0 * swing_time).unsqueeze(-1)
  accel = release_vel / swing_time
  windup = release_pose - 0.5 * release_vel * swing_time
  after = tau - swing_time
  speeding_up = tau <= swing_time
  pos = torch.where(
      speeding_up,
      windup + 0.5 * accel * tau**2,
      release_pose + release_vel * after - 0.5 * accel * after**2,
  )
  vel = torch.where(speeding_up, accel * tau, release_vel - accel * after)
  return pos, vel
