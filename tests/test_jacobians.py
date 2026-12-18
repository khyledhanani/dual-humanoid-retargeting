"""Analytic Jacobians against central finite differences on random two-robot states."""
import numpy as np
import pytest
from conftest import finite_difference, random_state, rel_err

from dualretarget.robot.constraints import ConstraintSettings, GeometricConstraints
from dualretarget.scar.correspondence import RobotSlots, SurfaceCorrespondence


@pytest.fixture(scope="module")
def corr():
    return SurfaceCorrespondence.load()


def test_slot_points_and_normals(robot, corr):
    slots = RobotSlots(robot, corr)
    rng = np.random.default_rng(0)
    for _ in range(2):
        q = random_state(robot, rng)
        for r in (0, 1):
            robot.forward(q)
            idx = rng.choice(len(corr), 40, replace=False)
            P, N = slots.world(r, idx)
            Jp, Jr = slots.body_jacobians(slots.body[r][idx])
            JX, JN = slots.point_jacobians(r, idx, P, Jp, Jr), slots.normal_jacobians(r, idx, N, Jr)

            def world(qq, k, r=r, idx=idx):
                robot.forward(qq)
                return slots.world(r, idx)[k]
            assert rel_err(JX, finite_difference(lambda qq: world(qq, 0), robot, q)) < 1e-5
            assert rel_err(JN, finite_difference(lambda qq: world(qq, 1), robot, q)) < 1e-5


def test_tangent_difference_is_identity(robot):
    q = random_state(robot, np.random.default_rng(1))
    J = finite_difference(lambda qq: robot.tangent_diff(q, qq), robot, q)
    assert rel_err(J, np.eye(70)) < 1e-6


def test_geometric_rows(robot):
    gc = GeometricConstraints(robot, ConstraintSettings(0.04, 0.04, -0.002, -0.003))
    rng = np.random.default_rng(2)
    errors = []
    for _ in range(3):
        q = random_state(robot, rng)
        robot.forward(q)
        phi, _, J, _ = gc.rows()
        for _ in range(4):
            u = rng.normal(size=70)
            u /= np.linalg.norm(u)
            h = 1e-5
            robot.forward(robot.integrate(q, h * u))
            pp = gc.rows(need_jac=False)[0]
            robot.forward(robot.integrate(q, -h * u))
            pm = gc.rows(need_jac=False)[0]
            if len(pp) != len(phi) or len(pm) != len(phi):
                continue                                     # the active set changed along this direction
            dd = (pp - pm) / (2 * h)
            errors.extend(np.abs(dd - J @ u) / np.maximum(np.abs(dd), 1e-3))
    assert errors and np.median(errors) < 1e-3


def test_scar_residual(corr):
    """Full SCAR residual (pose, normals, contact, context, temporal, foot) on a synthetic source."""
    from dualretarget.scar import SCAR
    from dualretarget.scar.config import SCARConfig
    from dualretarget.scar.source import SCARSource, build_contacts, build_context

    scar = SCAR(correspondence=corr)                        # no SMPL-X model: the source is synthetic
    robot = scar.robot
    rng = np.random.default_rng(3)
    q_tgt = random_state(robot, rng, separation=0.30)
    robot.forward(q_tgt)
    h = np.stack([scar.slots.world(a)[0] for a in (0, 1)])[None]
    normals = [scar.slots.world(a, corr.pose_sets[a])[1][None] for a in (0, 1)]
    c, nn = build_contacts(h[0], corr.region, SCARConfig(tau_in=0.05, tau_out=0.06))
    ctx = build_context(h[0], c, nn, corr.neighbors, SCARConfig())
    w = [np.ones(len(corr.pose_sets[a])) for a in (0, 1)]
    src = SCARSource(h, normals, list(corr.pose_sets), w, w, [c], [ctx], np.ones((1, 2, 2), bool), np.zeros((2, 3)),
                     np.zeros(2), 1.0, 0.0, (1.7, 1.7), np.zeros((1, 2, 55, 3)))
    q = robot.integrate(q_tgt, rng.normal(0, 0.05, 70))
    q_prev = robot.integrate(q, rng.normal(0, 0.01, 70))
    robot.forward(q)
    anchors = {(a, f): (scar.slots.world(a, corr.foot_slots[f])[0] + 0.01, corr.foot_slots[f])
               for a in (0, 1) for f in (0, 1)}
    e, J, parts = scar.residuals(0, src, q_prev, anchors)
    assert parts["contact"] > 0 and parts["context"] > 0

    def residual(qq):
        robot.forward(qq)
        return scar.residuals(0, src, q_prev, anchors, need_jac=False)[0]
    Jfd = finite_difference(residual, robot, q)
    n_foot = sum(3 * len(sl) for _, sl in anchors.values())
    head = len(e) - 70 - n_foot                            # temporal block is Gauss-Newton (identity), checked apart
    keep = np.r_[np.arange(head), np.arange(head + 70, len(e))]
    assert rel_err(J[keep], Jfd[keep]) < 1e-5
    assert rel_err(J[head:head + 70], Jfd[head:head + 70]) < 0.1


def test_rhythm_residual():
    """Rhythm residual (Laplacian, rotation, cross edges) against finite differences, reg block excluded."""
    from dualretarget.rhythm import Rhythm
    from dualretarget.rhythm.source import RhythmSource

    rhythm = Rhythm()
    rng = np.random.default_rng(4)
    q_tgt = random_state(rhythm.robot, rng, separation=0.5)
    rhythm.robot.forward(q_tgt)
    p, _ = rhythm.keypoints()
    p = p.reshape(1, 2, 21, 3)
    rot = np.stack([[rhythm.robot.data.xmat[b].reshape(3, 3).copy() for b in rhythm.rot_body[k]] for k in (0, 1)])[None]
    src = RhythmSource(p, p, rot, np.zeros((1, 2, 2), bool), np.ones(2), 1.0, 0.0, np.zeros((2, 3)), np.zeros(2))
    tab = rhythm.frame_tables(src, 0)
    q = rhythm.robot.integrate(q_tgt, rng.normal(0, 0.15, 70))
    q_prev = rhythm.robot.integrate(q, rng.normal(0, 0.02, 70))
    rhythm.robot.forward(q)
    e, J, _, _, _ = rhythm.residuals(0, src, tab, q_prev)

    def residual(qq):
        rhythm.robot.forward(qq)
        return rhythm.residuals(0, src, tab, q_prev, need_jac=False)[0]
    Jfd = finite_difference(residual, rhythm.robot, q)
    assert rel_err(J[:-70], Jfd[:-70]) < 1e-5
