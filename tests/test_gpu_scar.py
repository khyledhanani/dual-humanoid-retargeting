"""CPU reference comparisons for the optional CUDA backend."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import random_state
from test_smplx import fake_model

from dualretarget import SCAR, SCARGPU, InterXPair, SCARConfig, SMPLXBody
from dualretarget.scar.gpu import Geometry, Targets, _tensor
from dualretarget.scar.solver import DIAGNOSTICS
from dualretarget.scar.source import SCARSource, build_contacts, build_context, prepare_source

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)
pytest.importorskip("warp")
pytest.importorskip("mujoco_warp")


@pytest.fixture(scope="module")
def solver():
    s = SCAR(device="cuda", config=SCARConfig(iters_first_frame=3, iters_per_frame=2))
    assert isinstance(s, SCARGPU)
    return s


@pytest.fixture(scope="module")
def states(solver):
    rng = np.random.default_rng(123)
    qs = np.array([random_state(solver.robot, rng, rng.uniform(0.1, 0.55)) for _ in range(32)])
    qs[:, 2] -= 0.08
    return Geometry(solver, len(qs)), qs


def test_manifold(solver, states):
    f, qs = states
    robot = solver.robot
    dq = np.random.default_rng(42).normal(0, 0.3, (len(qs), 70))
    expected = np.stack([robot.integrate(q, v) for q, v in zip(qs, dq)])
    actual = f.integrate(_tensor(qs), _tensor(dq))
    np.testing.assert_allclose(actual.cpu(), expected, atol=1e-7, rtol=0)
    diff = f.tangent_diff(_tensor(qs), actual)
    reference = np.stack([robot.tangent_diff(q, p) for q, p in zip(qs, expected)])
    np.testing.assert_allclose(diff.cpu(), reference, atol=1e-7, rtol=0)


def test_double_kinematics(solver, states):
    f, qs = states
    f.forward(_tensor(qs))
    r = solver.robot
    for i, q in enumerate(qs):
        r.forward(q)
        lin, ang = solver.slots.body_jacobians(np.arange(1, r.model.nbody))
        for actual, expected in (
            (f.pos[i], r.data.xpos),
            (f.rot[i], r.data.xmat.reshape(-1, 3, 3)),
            (f.lin[i].mT, lin),
            (f.ang[i].mT, ang),
        ):
            np.testing.assert_allclose(actual.cpu(), expected, atol=1e-12, rtol=0)


def test_bounded_nearest():
    from scipy.spatial import cKDTree

    from dualretarget.scar.gpu_source import cuda_nearest

    rng = np.random.default_rng(45)
    points = rng.normal(size=(5, 2, 4096, 3))
    for h, queries in zip(points, cuda_nearest(points, 0.15, chunk=2), strict=True):
        for a in (0, 1):
            d, i = cKDTree(h[1 - a]).query(h[a], distance_upper_bound=0.150001)
            np.testing.assert_array_equal(queries[2 * a + 1], i)
            np.testing.assert_allclose(queries[2 * a], d, rtol=0, atol=1e-14)


def test_source(solver, tmp_path):
    fake_model(tmp_path / "SMPLX_NEUTRAL.npz", 0, 1)
    body = SMPLXBody(tmp_path)
    rng = np.random.default_rng(5)
    n = 64
    corr = replace(
        solver.corr,
        face=np.arange(n) % 2,
        region=solver.corr.region[:n],
        bary=rng.dirichlet(np.ones(3), n),
        pose_sets=(np.arange(n),) * 2,
        neighbors=np.arange(n)[:, None],
    )
    actor = dict(
        betas=np.zeros(10),
        root_orient=np.zeros((12, 3)),
        pose_body=np.zeros((12, 63)),
        pose_lhand=np.zeros((12, 45)),
        pose_rhand=np.zeros((12, 45)),
        trans=np.zeros((12, 3)),
    )
    pair = InterXPair("test", (actor, dict(actor, trans=np.full((12, 3), 0.01))))
    cpu = prepare_source(body, corr, pair, 4)
    gpu = prepare_source(body, corr, pair, 4, device="cuda")
    for key, value in vars(cpu).items():
        actual = getattr(gpu, key)
        if key in ("contexts", "contacts"):
            for a, b in zip(value, actual, strict=True):
                for field, v in vars(a).items():
                    np.testing.assert_allclose(v, getattr(b, field), atol=1e-6, rtol=0)
        elif key == "stats":
            assert actual == value
        else:
            np.testing.assert_allclose(value, actual, atol=1e-6, rtol=0)


@pytest.fixture(scope="module")
def collision_errors(solver, states):
    f, qs = states
    f.forward(_tensor(qs))
    p, m, j = f.rows()
    worst = f.worst_excess()
    errors = []
    seen = set()
    for i, q in enumerate(qs):
        solver.robot.forward(q)
        phi, margin, J, kind = solver.constraints.rows()
        seen.update(kind)
        valid = p[i].isfinite()
        np.testing.assert_allclose(p[i, valid].cpu(), phi, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(m[i, valid].cpu(), margin)
        np.testing.assert_allclose(worst[i].item(), solver.constraints.worst_excess(), atol=1e-5, rtol=0)
        errors.extend(abs(j[i, valid].cpu().numpy() - J).max(axis=1))
    assert seen == {0, 1, 2} and p.min() < -0.05 and p[p.isfinite()].max() > 0.02
    return np.asarray(errors)


def test_collision_rows(collision_errors):
    # Row set, ordering, margins, signs, signed distances and worst excess are
    # checked above. Guard against large Jacobian regressions separately.
    assert np.max(collision_errors) < 0.03


@pytest.mark.xfail(strict=True, reason="Warp float32 convex witnesses differ from mj_geomDistance near contact")
def test_collision_jacobian_target(collision_errors):
    assert np.max(collision_errors) < 1e-5


def synthetic(s, n):
    r, corr = s.robot, s.corr
    q = random_state(r, np.random.default_rng(3), 0.30)
    r.forward(q)
    h = np.stack([s.slots.world(a)[0] for a in (0, 1)])
    normals = [np.stack([s.slots.world(a, ids)[1]] * n) for a, ids in enumerate(corr.pose_sets)]
    c, nn = build_contacts(h, corr.region, s.config)
    x = build_context(h, c, nn, corr.neighbors, s.config)
    assert len(c) and len(x)
    weights = [np.ones(len(ps)) for ps in corr.pose_sets]
    src = SCARSource(
        np.stack([h] * n),
        normals,
        list(corr.pose_sets),
        weights,
        weights,
        [c] * n,
        [x] * n,
        np.ones((n, 2, 2), bool),
        np.array([[0, 0, 0.79], [0.6, 0, 0.79]]),
        np.array([0.0, np.pi]),
        1.0,
        0.0,
        (1.7, 1.7),
        np.zeros((n, 2, 55, 3)),
    )
    return src, q


def test_residuals(solver):
    s = solver
    src, prev = synthetic(s, 1)
    q = s.robot.integrate(prev, np.random.default_rng(7).normal(0, 0.05, 70))
    s.robot.forward(q)
    anchors = {
        (a, k): (s.slots.world(a, ids)[0] + 0.01, ids) for a in range(2) for k, ids in enumerate(s.corr.foot_slots)
    }
    e, J, parts = s.residuals(0, src, prev, anchors)
    f = Geometry(s, 1)
    targets = Targets(s, [src], 0, 1)
    f.forward(_tensor(q[None]))
    foot = _tensor(np.concatenate([p for p, _ in anchors.values()])[None])
    actual, jac, costs = targets.residuals(f, 0, _tensor(q[None]), _tensor(prev[None]), foot)
    mask = np.r_[
        np.ones(6 * sum(map(len, src.pose_sets)), bool),
        np.repeat(np.arange(s.config.contact_budget) < len(src.contacts[0]), 3),
        np.repeat(np.arange(s.config.context_budget) < len(src.contexts[0]), 3),
        np.ones(70 + 3 * foot.size(1), bool),
    ]
    np.testing.assert_allclose(actual[0, mask].cpu(), e, atol=1e-5, rtol=0)
    np.testing.assert_allclose(jac[0, mask].cpu(), J, atol=1e-5, rtol=0)
    np.testing.assert_allclose(costs[0].cpu(), list(parts.values()), atol=1e-5, rtol=0)


def test_qp(solver):
    from dualretarget.scar.gpu_qp import solve_batch

    rng = np.random.default_rng(14)
    r = solver.robot
    cfg = solver.config
    problems, expected = [], []
    for i in range(50):
        q = random_state(r, rng)
        J = rng.normal(size=(110, 70))
        e = rng.normal(size=110)
        Jg = rng.normal(0, 0.1, (25, 70))
        phi = rng.normal(0, 0.01, 25)
        if i == 0:
            Jg[0] = 0
            phi[0] = -0.02
        feasible = i == 0
        step = solver.step(q, None, e, J, phi, np.zeros(25), Jg, feasible)
        expected.append(step)
        lb, ub = np.full(70, -cfg.trust_region), np.full(70, cfg.trust_region)
        for ids, cols in zip(r.q_ids, r.joint_cols):
            lb[cols] = np.maximum(lb[cols], r.j_lower - q[ids])
            ub[cols] = np.minimum(ub[cols], r.j_upper - q[ids])
        problems.append(
            (J.T @ J + cfg.damping * np.eye(70), J.T @ e, lb, ub, Jg, -phi, feasible | (phi >= -cfg.envelope_tol))
        )
    args = [_tensor(np.stack(v)) for v in zip(*problems)]
    x, failed, fallback, residual = solve_batch(*args, _tensor(np.ones(50, bool)), cfg.slack_weight, cfg.envelope_tol)
    assert expected[0] is None and failed[0] and fallback[0]
    assert not fallback[1:].any()
    assert residual[1:].max() <= 1e-7
    np.testing.assert_allclose(x[1:].cpu(), np.stack(expected[1:]), atol=1e-5, rtol=0)


def test_mixed_batch(solver):
    a, b = synthetic(solver, 2)[0], synthetic(solver, 3)[0]
    b.root_init[1, 0] += 0.1
    b.support[:, 0, 0] = False
    solo = solver.solve_batch([a])[0]
    first, second = solver.solve_batch([a, b])
    assert len(first) == 2 and len(second) == 3
    assert tuple(first.diagnostics) == DIAGNOSTICS
    np.testing.assert_array_equal(solo.qpos, first.qpos)


def test_normal_equations_and_packed_rows(solver, states):
    """Test the production kernels independently of the SQP trajectory."""
    import warp as wp

    from dualretarget.scar.gpu_objective import Objective
    from dualretarget.scar.gpu_rows import packed_rows

    f, qs = states
    src, prev = synthetic(solver, 1)
    targets = Targets(solver, [src] * len(qs), 0, 1)
    q = _tensor(qs)
    previous = _tensor(np.tile(prev, (len(qs), 1)))
    f.forward(q)
    foot = f.slots(targets.feet) + 0.01
    e, J, parts = targets.residuals(f, 0, q, previous, foot)
    phi, margin, reference = f.rows()
    enabled = torch.ones(len(qs), dtype=torch.bool, device="cuda")
    obj = Objective(f, targets)
    obj.bind(targets)
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        delta = f.tangent_diff(previous, q)
        terms = obj.evaluate(torch.arange(len(qs), device="cuda"), enabled, foot, delta)
        H, g = obj.equations(*f.twists(), delta, enabled, enabled)
        rhs, jac, counts, _ = packed_rows(f, enabled, *f.twists(), obj.mask, 512)
    assert counts.max() < 512
    assert torch.equal(rhs[:, :phi.size(1)], margin - phi)
    assert rhs[:, phi.size(1):].isneginf().all()
    torch.testing.assert_close(jac[:, :phi.size(1)], reference, atol=1e-12, rtol=0)
    torch.testing.assert_close(H, J.mT @ J + solver.config.damping * targets.eye, atol=1e-10, rtol=0)
    torch.testing.assert_close(g, (J.mT @ e.unsqueeze(-1)).squeeze(-1), atol=1e-10, rtol=0)
    torch.testing.assert_close(terms, parts, atol=1e-10, rtol=0)


def test_independent_progress_and_block_boundary(solver):
    src = synthetic(solver, 34)[0]
    src.support[8:32, 0, 0] = False
    other = synthetic(solver, 3)[0]
    other.root_init[1, 0] += 0.15
    hands = np.random.default_rng(0).uniform(0, 0.3, (34, 2, 12))
    reports = []
    single = solver.solve(src, hands, lambda t, row: reports.append((t, row)))
    a, short, b = solver.solve_batch([src, other, src], [hands, None, hands])
    assert len(short) == 3
    assert [t for t, _ in reports] == list(range(34))
    for r in (a, b):
        np.testing.assert_array_equal(single.qpos, r.qpos)
        for k in DIAGNOSTICS:
            np.testing.assert_array_equal(single.diagnostics[k], r.diagnostics[k])
            np.testing.assert_array_equal(single.diagnostics[k], [row[k] for _, row in reports])
    for side, ids in enumerate(solver.robot.hand_q):
        np.testing.assert_array_equal(a.qpos[:, ids], solver.robot.hands.expand(hands[:, side]))


def test_graph_recapture_on_row_overflow(solver, monkeypatch):
    from dualretarget.scar.gpu_steps import Steps

    src = synthetic(solver, 2)[0]
    ref = solver.solve_batch([src])[0]
    init = Steps.__init__
    widths = []
    capture = Steps.capture

    def narrow(self, *args):
        init(self, *args)
        self.width = 1

    def record(self):
        widths.append(self.width)
        capture(self)

    monkeypatch.setattr(Steps, "__init__", narrow)
    monkeypatch.setattr(Steps, "capture", record)
    before = solver.qp_count
    result = solver.solve_batch([src])[0]
    assert widths[0] == 1 and widths[-1] > 1
    assert solver.qp_count - before == ref.diagnostics["iters"].sum()
    np.testing.assert_array_equal(result.qpos, ref.qpos)


def test_graph_deferred_recovery(solver, monkeypatch):
    from dualretarget.scar import gpu_steps

    src = synthetic(solver, 2)[0]
    start = solver.fallback_count
    ref = solver.solve_batch([src, src])[1]
    normal = (solver.fallback_count - start) // 2
    solve = gpu_steps.solve_batch

    def force_failure(H, g, lb, ub, J, rhs, protect, active, *args, **kwargs):
        x, failed, fallback, error = solve(H, g, lb, ub, J, rhs, protect, active, *args, **kwargs)
        # The first world must get a new step outside the graph before it commits.
        fallback[0] = active[0]
        x[0].fill_(torch.nan)
        return x, failed, fallback, error

    monkeypatch.setattr(gpu_steps, "solve_batch", force_failure)
    before = solver.fallback_count
    recovered, other = solver.solve_batch([src, src])
    assert solver.fallback_count - before - normal == recovered.diagnostics["iters"].sum() > 0
    assert np.isfinite(recovered.qpos).all()
    assert "qp_fail" not in recovered.diagnostics["stop"]
    np.testing.assert_allclose(recovered.qpos, ref.qpos, atol=1e-4, rtol=0)
    np.testing.assert_array_equal(other.qpos, ref.qpos)


def test_grid_and_vectorized_selection(solver):
    from dualretarget.scar.gpu_source import cuda_contacts, cuda_context, cuda_nearest, unique_rings

    rng = np.random.default_rng(90)
    cfg = replace(solver.config, contact_budget=12, context_budget=18)
    n = 128
    rings = rng.integers(-1, n, (n, 10))
    rings[:, -1] = -1
    region = rng.integers(0, 4, n)
    h = rng.normal(size=(4, 2, n, 3))
    h[:, 1, :48] = h[:, 0, :48] + 0.005
    # Force clamped grid cells, and retain a pair in the hysteresis band.
    h[:, :, -1] += 100.0
    h[:, 1, 0] = h[:, 0, 0] + np.array([0.01, 0.025, 0.025, 0.04])[:, None] * [1, 0, 0]
    previous = None
    for frame, nn in zip(h, cuda_nearest(h, cfg.context_radius), strict=True):
        expected, _ = build_contacts(frame, region, cfg, previous, nn=nn)
        actual = cuda_contacts(frame, region, cfg, previous, nn)
        context = build_context(frame, expected, nn, rings, cfg)
        fast = cuda_context(frame, actual, nn, unique_rings(rings), cfg)
        for a, b in ((expected, actual), (context, fast)):
            for k, value in vars(a).items():
                np.testing.assert_allclose(value, getattr(b, k), atol=1e-13, rtol=0)
        previous = expected


def test_minimum_distance_screening(solver):
    import mujoco

    from dualretarget.scar.gpu_distance import robot_distances

    robot = solver.robot
    rng = np.random.default_rng(631)
    poses = np.stack([random_state(robot, rng, d) for d in (0.04, 0.17, 0.28, 0.46, 0.66, 0.87, 1.5, 3.0)])
    expected = []
    for q in poses:
        robot.forward(q)
        expected.append(min(mujoco.mj_geomDistance(robot.model, robot.data, int(a), int(b), 0.2, None)
                            for a in robot.geoms[0] for b in robot.geoms[1]))
    assert min(expected) < 0 and max(expected) == 0.2
    # A one-pair shortlist forces the fallback on overlapping poses.
    for width in (1, 96):
        np.testing.assert_array_equal(robot_distances(robot, poses, width=width, chunk=3), expected)


def test_context_ties_and_empty_budget(solver):
    from dualretarget.scar.gpu_source import cuda_context, cuda_nearest, unique_rings

    n = 40
    h = np.zeros((2, n, 3))
    h[:, :, 0] = np.arange(n)
    h[1, :, 1] = 0.05
    neighbors = np.full((n, 2), -1, dtype=np.int64)
    nn = next(cuda_nearest(h[None], solver.config.context_radius))
    for budget in (0, 5):
        cfg = replace(solver.config, context_budget=budget)
        contacts, _ = build_contacts(h, np.zeros(n, int), cfg, nn=nn)
        ref = build_context(h, contacts, nn, neighbors, cfg)
        result = cuda_context(h, contacts, nn, unique_rings(neighbors), cfg)
        for name, value in vars(ref).items():
            np.testing.assert_array_equal(getattr(result, name), value)


def test_device_normals():
    from dualretarget.scar.gpu_source import cuda_normals
    from dualretarget.scar.source import triangle_frames

    rng = np.random.default_rng(731)
    triangles = rng.normal(size=(35, 13, 3, 3))
    faces = np.arange(39).reshape(-1, 3)
    frames = triangle_frames(triangles.reshape(35, 39, 3), faces)
    ref = frames[0]
    normals = rng.normal(size=(13, 3))
    rotation = np.einsum("tkab,kcb->tkac", frames, ref)
    expected = np.einsum("tkab,kb->tka", rotation, normals)
    actual = cuda_normals(_tensor(triangles), ref, normals)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)


def test_compact_qp_bounds_and_slacks():
    from dualretarget.scar.gpu_qp import solve_batch

    # Independent scalar problems with simultaneous lower, upper, soft and hard rows.
    h = torch.eye(70, device="cuda", dtype=torch.float64)[None]
    g = h.new_zeros(1, 70)
    g[0, :4] = _tensor([2., -2., 0., 100.], torch.float64)
    lb, ub = torch.full_like(g, -0.1), torch.full_like(g, 0.1)
    jac = h[:, 2:4]
    rhs = h.new_full((1, 2), 0.01)
    step, failed, fallback, kkt = solve_batch(h, g, lb, ub, jac, rhs,
                                             _tensor([[False, True]]), _tensor([True]), 1e4, 0.0045)
    assert not (failed.any() or fallback.any())
    assert kkt.max() <= 1e-7
    np.testing.assert_allclose(step[0, :4].cpu(), [-0.1, 0.1, 100 / 10001, 0.0055], atol=1e-10, rtol=0)


def test_tied_floor_witness(solver):
    """Two equally low vertices can arrive in either order on the GPU."""
    import mujoco
    import warp as wp

    from dualretarget.scar.gpu_rows import packed_rows, resolve_floor_ties

    robot = solver.robot
    # Use the real ankle mesh in a standing pose, but supply a synthetic pair of
    # equal-depth contacts so this test does not rely on Warp's contact order.
    q = robot.standing_qpos([[0, 0, 0.59], [1, 0, 0.79]], [0, 0])
    robot.forward(q)
    phi, _, cpu_jac, kind = solver.constraints.rows()
    ankle = robot.model.body("left_ankle_pitch_link").id
    geom = int(robot.model.body_geomadr[ankle])
    fromto = np.zeros(6)

    height = mujoco.mj_geomDistance(robot.model, robot.data, robot.floor_geom, geom,
                                    solver.config.floor_activation, fromto)
    assert height < solver.config.floor_activation
    # Both ankles may have identical height. Compare directly to the derivative
    # of the precise MuJoCo witness for the requested body.
    derivative = np.zeros((3, robot.model.nv))
    mujoco.mj_jac(robot.model, robot.data, derivative, None, fromto[3:], ankle)
    expected = derivative[2, robot.active]
    assert np.any(np.all(cpu_jac[(kind == 0) & (phi == height)] == expected, 1))
    f = Geometry(solver, 2)
    trial = _tensor(np.stack([q, q]))
    f.forward(trial)
    w, pair, dist, pos, mat = f.contacts
    f.counters[0][0] = 4
    w[:4] = _tensor([0, 0, 1, 1])
    pair[:4] = _tensor([robot.floor_geom, geom])
    dist[:4] = height
    pos[:4] = _tensor([[0, -0.1, 0], [0, 0.1, 0], [0, 0.1, 0], [0, -0.1, 0]])
    mat[:4, 0] = _tensor([0., 0., 1.])
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        _, jac, counts, ties = packed_rows(f, _tensor([True, True]), *f.twists(), f.mask.int(), 4)
    assert counts.tolist() == [2, 2]
    assert (ties >= 0).sum().item() == 2
    assert resolve_floor_ties(solver, trial, ties, jac).tolist() == [0, 1]
    np.testing.assert_array_equal(jac[:, 0].cpu(), np.stack([expected, expected]))
    assert not jac[:, 1:].any()
