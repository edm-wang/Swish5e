import math

import mujoco
import numpy as np
import torch

from swish5e.baseline import throw_model
from swish5e.robots.ur5e import constant
from swish5e.robots.ur5e import scene


def _release_state(pan: float, joint_vel: np.ndarray):
  """Ball position and velocity at the release pose, from MuJoCo itself."""
  model = scene.ur5e().compile()
  data = mujoco.MjData(model)
  qpos = (pan, *constant.RELEASE_POSE, *constant.WRIST_HOLD)
  for name, value in zip(constant.JOINTS, qpos):
    data.joint(name).qpos = value
  for name, value in zip(constant.JOINTS[1:4], joint_vel):
    data.joint(name).qvel = value
  mujoco.mj_forward(model, data)
  site_id = model.site(constant.CRADLE_SITE).id
  jacp = np.zeros((3, model.nv))
  mujoco.mj_jacSite(model, data, jacp, None, site_id)
  return data.site_xpos[site_id].copy(), jacp @ data.qvel


def test_planned_release_velocity_reaches_the_hoop():
  model = throw_model.ur5e_throw_model()
  angle = math.radians(50.0)
  hoops = torch.tensor(
      [[2.0, 0.0, 0.6], [1.5, 0.7, 0.4], [1.8, -0.9, 0.9]], dtype=torch.float64
  )
  pan, joint_vel, speed = model.plan(hoops, angle)
  for i, hoop in enumerate(hoops.numpy()):
    pos, vel = _release_state(float(pan[i]), joint_vel[i].numpy())
    assert math.isclose(np.linalg.norm(vel), float(speed[i]), rel_tol=1e-6)
    # Fly the ball as a drag-free projectile down to rim height.
    drop = hoop[2] - pos[2]
    t = (vel[2] + math.sqrt(vel[2] ** 2 - 2 * 9.81 * drop)) / 9.81
    np.testing.assert_allclose(pos[:2] + vel[:2] * t, hoop[:2], atol=1e-6)


def test_swing_reaches_release_state_at_release_time():
  pose = torch.tensor([[-2.6, 0.5, -1.2]])
  vel = torch.tensor([[4.0, 0.3, 2.0]])
  q, qd = throw_model.swing(torch.tensor([0.6]), pose, vel, 0.2, 0.4)
  assert torch.allclose(q, pose) and torch.allclose(qd, vel)
  q0, qd0 = throw_model.swing(torch.tensor([0.0]), pose, vel, 0.2, 0.4)
  assert torch.allclose(q0, pose - 0.5 * vel * 0.4)
  assert torch.count_nonzero(qd0) == 0
