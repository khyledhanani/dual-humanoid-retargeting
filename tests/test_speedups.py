"""The speed-ups must not change any number: each fast path is compared with the plain computation it replaces."""
import mujoco
import numpy as np
import pytest
from conftest import random_state

from dualretarget.robot.constraints import ConstraintSettings, GeometricConstraints


class SphereOnly(GeometricConstraints):
    """The constraint rows with the bounding-sphere prefilter alone (no box test)."""

    def _floor_far(self, gs, centre, R):
        return self.d.geom_xpos[gs, 2] - self.m.geom_rbound[gs] > self.settings.floor_activation

    def _pairs_near(self, centre, R):
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        dist = np.linalg.norm(self.d.geom_xpos[a] - self.d.geom_xpos[b], axis=1)
        return dist <= self.pair_rsum + self.settings.collision_activation


@pytest.mark.parametrize("activation", [0.04, 0.10])
def test_box_prefilter_keeps_every_row(robot, activation):
    settings = ConstraintSettings(floor_activation=activation, collision_activation=activation, floor_margin=-0.002,
                                  collision_margin=-0.003)
    fast, plain = GeometricConstraints(robot, settings), SphereOnly(robot, settings)
    rng = np.random.default_rng(1)
    n_rows = 0
    for _ in range(30):
        q = random_state(robot, rng, separation=rng.uniform(0.2, 0.45))
        q[2] = q[robot.partner_q + 2] = rng.uniform(0.70, 0.80)          # some floor rows too
        robot.forward(q)
        rows_fast, rows_plain = fast.rows(), plain.rows()
        for x, y in zip(rows_fast, rows_plain):
            assert np.array_equal(x, y)
        n_rows += len(rows_plain[0])
    assert n_rows > 100                                                   # the states do produce rows


def test_kinematic_forward_matches_mj_forward(robot):
    rng = np.random.default_rng(2)
    q = random_state(robot, rng)
    robot.forward(q)
    fields = ("xpos", "xmat", "geom_xpos", "geom_xmat", "subtree_com", "cdof")
    fast = {f: getattr(robot.data, f).copy() for f in fields}
    jac_fast = np.zeros((3, robot.model.nv))
    mujoco.mj_jac(robot.model, robot.data, jac_fast, None, np.array([0.1, 0.2, 0.9]), 5)
    mujoco.mj_forward(robot.model, robot.data)
    for f in fields:
        assert np.array_equal(fast[f], getattr(robot.data, f)), f
    jac_full = np.zeros((3, robot.model.nv))
    mujoco.mj_jac(robot.model, robot.data, jac_full, None, np.array([0.1, 0.2, 0.9]), 5)
    assert np.array_equal(jac_fast, jac_full)


def test_run_parallel_keeps_task_order():
    from dualretarget.parallel import run_parallel
    tasks = [-5, -1, -3, -2, -4]
    assert list(run_parallel(abs, tasks, 2, ordered=True)) == [5, 1, 3, 2, 4]
    assert sorted(run_parallel(abs, tasks, 2)) == [1, 2, 3, 4, 5]


def test_distance_bounds_match_exhaustive_queries(robot):
    rng = np.random.default_rng(27)
    for separation in (0.13, 0.28, 0.41, 0.57, 0.8, 1.5):
        robot.forward(random_state(robot, rng, separation))
        expected = min(mujoco.mj_geomDistance(robot.model, robot.data, int(a), int(b), 0.2, None)
                       for a in robot.geoms[0] for b in robot.geoms[1])
        assert robot.min_robot_distance() == expected


def test_replay_empty_constraint_set(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from check_scar_gpu import replay

    excess = iter([-np.inf, 0.005, np.nextafter(0.005, np.inf), np.inf, np.nan])
    solver = SimpleNamespace(config=SimpleNamespace(acceptance_tol=0.005), violation=lambda q, prev: next(excess))
    _, invalid = replay(solver, SimpleNamespace(qpos=np.zeros((5, 120))), 0)
    assert invalid.tolist() == [False, False, True, True, True]
