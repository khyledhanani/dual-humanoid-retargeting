import mujoco
import numpy as np
import pytest

from dualretarget.robot.model import DualG1, yaw_quat_wxyz


@pytest.fixture(scope="session")
def robot():
    return DualG1()


def random_state(robot: DualG1, rng, separation=0.32):
    """Two robots facing each other at random joint angles, slightly tilted, open hands."""
    q = np.zeros(robot.nq)
    q[0:3] = [0, 0, 0.78]
    q[3:7] = yaw_quat_wxyz(rng.uniform(-0.3, 0.3))
    pq = robot.partner_q
    q[pq:pq + 3] = [separation, 0.02, 0.78]
    q[pq + 3:pq + 7] = yaw_quat_wxyz(np.pi + rng.uniform(-0.3, 0.3))
    for ids in robot.q_ids:
        q[ids] = rng.uniform(robot.j_lower * 0.5, robot.j_upper * 0.5)
    tilt = np.zeros(robot.model.nv)
    tilt[3:6] = rng.normal(0, 0.15, 3)
    mujoco.mj_integratePos(robot.model, q, tilt, 1.0)
    act = robot.hands.open_pose
    return robot.with_hands(q, act, act)


def finite_difference(fun, robot: DualG1, q, h=1e-6):
    """Central differences of fun(q) along each of the 70 tangent coordinates: (..., 70)."""
    cols = []
    for k in range(len(robot.active)):
        e = np.zeros(len(robot.active))
        e[k] = h
        cols.append((fun(robot.integrate(q, e)) - fun(robot.integrate(q, -e))) / (2 * h))
    return np.stack(cols, -1)


def rel_err(A, B):
    return float(np.abs(A - B).max() / max(np.abs(B).max(), 1e-9))
