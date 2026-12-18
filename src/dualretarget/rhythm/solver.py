"""Rhythm IAMR (Chen et al., arXiv 2603.02856v3, Sec. III-A and App. A) for two G1 + Inspire robots.

    J(q_t) = w_self J_self + w_inter J_inter + w_reg J_reg
    J_self  = sum_k |L_k(f(q^k)) - L_k(P_ind^k)|^2 + lambda_rot sum_b |theta_b(q^k) (-) theta_b^src|^2
    J_inter = sum_(i,j) w_ij |(f_i(q^1) - f_j(q^2)) - (p_uni_i^1 - p_uni_j^2)|^2,   w_ij = omega_max exp(-gamma d_ij)
    J_reg   = |q_t (-) q_{t-1}|^2

L_k is the Laplacian of person k's interaction mesh (Delaunay tetrahedralisation of its 21 keypoints); the cross
edges (i, j) are the person-1 / person-2 edges of the joint mesh of both people. Each frame is solved by SQP from the
previous frame under joint limits, a trust region, linearised non-penetration (phi + J dq >= -eps_safe, floor,
robot-robot and self) and foot stick (|p_foot + J dq - anchor|_inf <= eps_stick for feet in strict contact).
"""
from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
from scipy.spatial import Delaunay, QhullError
from scipy.spatial.transform import Rotation

from ..human.interx import InterXPair, measured_hands_50hz
from ..qp import solve_qp
from ..result import RetargetResult
from ..robot.constraints import ConstraintSettings, GeometricConstraints
from ..robot.model import ROBOT_PREFIXES, DualG1
from .config import RhythmConfig
from .keypoints import FOOT_KEYPOINTS, N_KEYPOINTS, RobotKeypoints
from .source import ROTATION_LINKS, RhythmSource, prepare_source

FrameCallback = Callable[[int, dict], None]
DIAGNOSTICS = ("valid", "violation", "stick_violation", "iters", "elastic", "stop", "lap", "rot", "inter", "reg",
               "objective", "n_edges", "n_stick")


def skew3(v):
    return np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])


def inv_left_jacobian(phi):
    """J_l^{-1}(phi) of SO(3): log(exp(w) exp(phi)) = phi + J_l^{-1}(phi) w + O(w^2)."""
    th = float(np.linalg.norm(phi))
    K = skew3(phi)
    if th < 1e-6:
        return np.eye(3) - 0.5 * K + K @ K / 12.0
    return np.eye(3) - 0.5 * K + (1.0 / th ** 2 - (1.0 + np.cos(th)) / (2.0 * th * np.sin(th))) * (K @ K)


def delaunay(P):
    try:
        return Delaunay(P).simplices
    except QhullError:
        return Delaunay(P, qhull_options="QJ").simplices


def adjacency(tetrahedra, n: int) -> list[list[int]]:
    adj = [set() for _ in range(n)]
    for tet in tetrahedra:
        for i in range(4):
            for j in range(i + 1, 4):
                u, v = int(tet[i]), int(tet[j])
                adj[u].add(v)
                adj[v].add(u)
    return [sorted(s) for s in adj]


def laplacian(vertices: np.ndarray, adj: list[list[int]], eps: float) -> np.ndarray:
    """Inverse-distance weighted graph Laplacian: L_ii = 1, L_ij = -w_ij, w_ij proportional to 1 / (d_ij + eps)."""
    n = len(vertices)
    L = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        nbrs = adj[i]
        if not nbrs:
            continue
        dists = np.linalg.norm(vertices[i] - vertices[nbrs], axis=1)
        w = 1.0 / (dists + eps)
        w /= np.sum(w)
        L[i, i] = 1.0
        for j, nb in enumerate(nbrs):
            L[i, nb] = -w[j]
    return L


class Rhythm:
    """Retarget an Inter-X recording with Rhythm's interaction-aware multi-robot retargeting.

    >>> result = Rhythm().retarget(InterXPair.load("~/data/inter-x", "G005T002A011R002"))
    >>> literal = Rhythm(RhythmConfig.literal()).retarget(pair)    # the method exactly as published
    """

    def __init__(self, config: RhythmConfig | None = None):
        self.config = cfg = config or RhythmConfig()
        self.robot = robot = DualG1()
        self.constraints = GeometricConstraints(robot, ConstraintSettings(
            floor_activation=cfg.activation_distance, collision_activation=cfg.activation_distance,
            floor_margin=-cfg.eps_safe, collision_margin=-cfg.eps_safe, max_floor_rows=cfg.max_floor_rows,
            tree_exclude=cfg.tree_exclude))
        self.keypoints = RobotKeypoints(robot)
        m = robot.model
        self.rot_body = [[m.body(p + name).id for name, _, _ in ROTATION_LINKS] for p in ROBOT_PREFIXES]
        self.trust = np.tile(np.r_[[cfg.trust_root_linear] * 3, [cfg.trust_root_angular] * 3,
                                   [cfg.trust_joint] * 29], 2)
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        self._fromto = np.zeros(6)
        # finger bodies (hand subtree without the palm) -> (robot, side)
        self.finger_hand = {}
        for r in (0, 1):
            for side in (0, 1):
                root = self.constraints.hand_roots[r][side]
                for b in range(m.nbody):
                    x = b
                    while x > 0 and x != root:
                        x = int(m.body_parentid[x])
                    if x == root and b != root:
                        self.finger_hand[b] = (r, side)

    @property
    def method(self) -> str:
        """``rhythm`` (all corrections), ``rhythm_literal`` (none) or ``rhythm_custom``."""
        flags = (self.config.line_search, self.config.hold_stance_anchor, self.config.finger_yield)
        if all(flags):
            return "rhythm"
        return "rhythm_custom" if any(flags) else "rhythm_literal"

    # ------------------------------------------------------------------ public API
    def prepare(self, pair: InterXPair, n_frames: int | None = None, start: int = 0) -> RhythmSource:
        n = pair.n_frames - start if n_frames is None else n_frames
        return prepare_source(pair, n, self.config, start)

    def retarget(self, pair: InterXPair, n_frames: int | None = None, start: int = 0, hands: np.ndarray | None = None,
                 callback: FrameCallback | None = None) -> RetargetResult:
        """Retarget frames start .. start + n_frames - 1 (default: to the end of the recording).

        ``hands`` (T, 2, 12) are Inspire actuations used as inputs; by default the people's measured fingers.
        """
        src = self.prepare(pair, n_frames, start)
        if hands is None:
            hands = measured_hands_50hz(pair)[start:start + len(src)]
        result = self.solve(src, hands, callback)
        result.metadata.update(recording_id=pair.recording_id, start=start, scale=src.scale_uni,
                               person_scale=src.scale.tolist(), floor=src.floor, config=_config_dict(self.config))
        return result

    def solve(self, src: RhythmSource, hands: np.ndarray, callback: FrameCallback | None = None) -> RetargetResult:
        """Solve all frames of a prepared source. ``hands`` is (T, 2, 12)."""
        cfg, robot = self.config, self.robot
        open_hand = robot.hands.act_lower.astype(np.float64)
        out = {k: [] for k in ("qpos", "yield") + DIAGNOSTICS}
        used = [[], []]
        q_nom = robot.standing_qpos(src.root_init, src.yaw_init)
        q_prev = q_nom                                     # Algorithm 1: q_0 = q_nom
        held = {}
        for t in range(len(src)):
            if cfg.hold_stance_anchor:
                acts = [np.asarray(hands[t, 0], np.float64), np.asarray(hands[t, 1], np.float64)]
            else:
                acts = [hands[t, 0], hands[t, 1]]
            q_base = q_nom if t == 0 else q_prev
            q0 = robot.with_hands(q_base, *acts)
            q_ref = robot.with_hands(q_prev, *acts)
            if not cfg.hold_stance_anchor:
                held = {}
            if t > 0:                                      # feet in strict contact at t-1 and t
                robot.forward(q_ref)
                p_prev, _ = self.keypoints()
                for k in (0, 1):
                    for f in (0, 1):
                        if src.support[t, k, f] and src.support[t - 1, k, f]:
                            if not cfg.hold_stance_anchor or (k, f) not in held:
                                held[(k, f)] = p_prev[k * N_KEYPOINTS + FOOT_KEYPOINTS[f]].copy()
                        elif cfg.hold_stance_anchor:
                            held.pop((k, f), None)
            iters = cfg.iters_first_frame if t == 0 else cfg.iters_per_frame
            q, info = self.solve_frame(t, src, q0, q_ref, dict(held), iters)
            alpha = np.zeros(4)                            # finger yield per hand: A.L, A.R, B.L, B.R
            if cfg.finger_yield and info["violation"] > cfg.acceptance_tol:
                q, info, acts, alpha = self._yield_fingers(t, src, q, info, acts, q_base, q_ref, held, iters, open_hand)
            used[0].append(acts[0])
            used[1].append(acts[1])
            out["yield"].append(alpha)
            out["qpos"].append(q.copy())
            for k in DIAGNOSTICS:
                out[k].append(info[k])
            q_prev = q
            if callback is not None:
                callback(t, info)
        if not cfg.finger_yield:
            out.pop("yield")
        return RetargetResult.from_solution(self.method, robot, np.array(out.pop("qpos")), np.array(used[0]),
                                            np.array(used[1]), {k: np.array(v) for k, v in out.items()})

    # ------------------------------------------------------------------ per-frame graph
    def frame_tables(self, src: RhythmSource, t: int) -> dict:
        cfg = self.config
        L, Ltgt = [], []
        for k in (0, 1):
            P = src.p_ind[t, k]
            Lk = laplacian(P, adjacency(delaunay(P), N_KEYPOINTS), cfg.laplacian_eps)
            L.append(Lk)
            Ltgt.append(Lk @ P)
        U = src.p_uni[t].reshape(2 * N_KEYPOINTS, 3)
        edges = set()
        for tet in delaunay(U):
            for x in range(4):
                for y in range(x + 1, 4):
                    a, b = sorted((int(tet[x]), int(tet[y])))
                    if a < N_KEYPOINTS <= b:
                        edges.add((a, b - N_KEYPOINTS))
        E = np.array(sorted(edges), np.int64).reshape(-1, 2)
        dtgt = U[E[:, 0]] - U[N_KEYPOINTS + E[:, 1]]
        w = cfg.omega_max * np.exp(-cfg.gamma * np.linalg.norm(dtgt, axis=1))
        return dict(L=L, Ltgt=Ltgt, E=E, dtgt=dtgt, w=w)

    # ------------------------------------------------------------------ objective
    def residuals(self, t, src, tab, q_prev, need_jac=True):
        """Weighted residual e (|e|^2 = J(q_t)), its Jacobian, per-term costs and the keypoints at the current state."""
        cfg, robot = self.config, self.robot
        m, d, N = robot.model, robot.data, N_KEYPOINTS
        p, Jkp = self.keypoints()                                          # (42, 3), (126, 70)
        es, Js, parts = [], [], {}
        c = 0.0
        for k in (0, 1):
            L = tab["L"][k]
            r = (L @ p[k * N:(k + 1) * N] - tab["Ltgt"][k]).reshape(-1)
            es.append(np.sqrt(cfg.w_self) * r)
            c += cfg.w_self * float(r @ r)
            if need_jac:
                Js.append(np.sqrt(cfg.w_self) * (np.kron(L, np.eye(3)) @ Jkp[3 * k * N:3 * (k + 1) * N]))
        parts["lap"] = c
        c = 0.0
        wr = np.sqrt(cfg.w_self * cfg.lambda_rot)
        for k in (0, 1):
            for li, bid in enumerate(self.rot_body[k]):
                R = d.xmat[bid].reshape(3, 3)
                phi = Rotation.from_matrix(R @ src.rot[t, k, li].T).as_rotvec()
                es.append(wr * phi)
                c += wr ** 2 * float(phi @ phi)
                if need_jac:
                    mujoco.mj_jacBody(m, d, self._jacp, self._jacr, int(bid))
                    Js.append(wr * (inv_left_jacobian(phi) @ self._jacr[:, robot.active]))
        parts["rot"] = c
        E = tab["E"]
        r = (p[E[:, 0]] - p[N + E[:, 1]]) - tab["dtgt"]
        sw = np.sqrt(cfg.w_inter * tab["w"])[:, None]
        es.append((sw * r).reshape(-1))
        parts["inter"] = float(((sw * r) ** 2).sum())
        if need_jac:
            Jp = Jkp.reshape(2 * N, 3, -1)
            Js.append((sw[:, :, None] * (Jp[E[:, 0]] - Jp[N + E[:, 1]])).reshape(-1, Jkp.shape[1]))
        dq = robot.tangent_diff(q_prev, d.qpos)
        es.append(np.sqrt(cfg.w_reg) * dq)
        parts["reg"] = cfg.w_reg * float(dq @ dq)
        if need_jac:
            Js.append(np.sqrt(cfg.w_reg) * np.eye(len(dq)))              # Gauss-Newton (exact for joints)
        e = np.concatenate(es)
        return e, (np.concatenate(Js) if need_jac else None), parts, p, Jkp

    def stick_rows(self, p, Jkp, anchors):
        Jf, rf = [], []
        for (k, f), anchor in anchors.items():
            i = k * N_KEYPOINTS + FOOT_KEYPOINTS[f]
            Jf.append(Jkp[3 * i:3 * i + 3])
            rf.append(p[i] - anchor)
        if not Jf:
            return np.zeros((0, Jkp.shape[1])), np.zeros(0)
        return np.vstack(Jf), np.concatenate(rf)

    # ------------------------------------------------------------------ QP
    def step(self, q, e, J, phi, marg, Jg, Jf, rf, elastic):
        """min 1/2 |e + J dq|^2 s.t. box, phi + Jg dq >= marg, |rf + Jf dq| <= eps_stick (slack on both if elastic)."""
        cfg, robot, n = self.config, self.robot, J.shape[1]
        lb, ub = -self.trust.copy(), self.trust.copy()
        for r, qids in enumerate(robot.q_ids):
            jc = robot.joint_cols[r]
            lb[jc] = np.maximum(lb[jc], robot.j_lower - q[qids])
            ub[jc] = np.minimum(ub[jc], robot.j_upper - q[qids])
        bad = lb > ub
        if bad.any():
            lb[bad] = ub[bad] = 0.5 * (lb[bad] + ub[bad])
        G = np.vstack([-Jg, Jf, -Jf]) if len(phi) or len(rf) else np.zeros((0, n))
        h = np.r_[phi - marg, cfg.eps_stick - rf, cfg.eps_stick + rf]
        k = len(h) if elastic else 0
        P = np.zeros((n + k, n + k))
        P[:n, :n] = J.T @ J
        cvec = np.zeros(n + k)
        cvec[:n] = J.T @ e
        A = [np.hstack([np.eye(n), np.zeros((n, k))]), np.hstack([-np.eye(n), np.zeros((n, k))])]
        b = [ub, -lb]
        if len(h):
            A.append(np.hstack([G, -np.eye(len(h))[:, :k]]) if k else G)
            b.append(h)
        if k:
            P[n:, n:] = cfg.elastic_quadratic * np.eye(k)
            cvec[n:] = cfg.elastic_linear
            A.append(np.hstack([np.zeros((k, n)), -np.eye(k)]))
            b.append(np.zeros(k))
        x = solve_qp(P, cvec, np.vstack(A), np.concatenate(b))
        return None if x is None else np.clip(x[:n], lb, ub)

    # ------------------------------------------------------------------ frame
    def merit(self, t, src, tab, q_prev, q, anchors):
        """(f, V) at q: objective and worst constraint excess (geometric rows and stick rows; <= 0 when all hold)."""
        self.robot.forward(q)
        e, _, _, p, Jkp = self.residuals(t, src, tab, q_prev, need_jac=False)
        phi, marg, _, _ = self.constraints.rows(need_jac=False)
        _, rf = self.stick_rows(p, Jkp, anchors)
        v_geo = float((marg - phi).max()) if len(phi) else -1.0
        v_stick = float(np.abs(rf).max() - self.config.eps_stick) if len(rf) else -1.0
        return float(e @ e), max(v_geo, v_stick)

    def solve_frame(self, t, src, q0, q_prev, anchors, iters):
        cfg, robot = self.config, self.robot
        q = q0.copy()
        tab = self.frame_tables(src, t)
        info = dict(iters=0, elastic=0, stop="max_iters", n_edges=len(tab["E"]), n_stick=len(anchors))
        if cfg.line_search:
            f, V = self.merit(t, src, tab, q_prev, q, anchors)
        for it in range(iters):
            robot.forward(q)
            e, J, _, p, Jkp = self.residuals(t, src, tab, q_prev)
            phi, marg, Jg, _ = self.constraints.rows()
            Jg = Jg if len(phi) else np.zeros((0, J.shape[1]))
            Jf, rf = self.stick_rows(p, Jkp, anchors)
            dq = self.step(q, e, J, phi, marg, Jg, Jf, rf, elastic=False)
            if dq is None:
                info["elastic"] += 1
                dq = self.step(q, e, J, phi, marg, Jg, Jf, rf, elastic=True)
            info["iters"] = it + 1
            if dq is None:
                info["stop"] = "qp_fail"
                break
            if not cfg.line_search:                        # Rhythm as published: take the full step
                q = robot.integrate(q, dq)
                if float(np.linalg.norm(dq)) < cfg.step_tol:
                    info["stop"] = "small_step"
                    break
                continue
            if float(np.linalg.norm(dq)) < cfg.step_tol:
                info["stop"] = "small_step"
                break
            feasible = V <= cfg.acceptance_tol
            accepted = False
            for z in cfg.step_sizes:
                qc = robot.integrate(q, z * dq)
                fc, Vc = self.merit(t, src, tab, q_prev, qc, anchors)
                if feasible:
                    ok = Vc <= cfg.acceptance_tol and fc <= f
                else:
                    ok = Vc < V - cfg.violation_tol or (abs(Vc - V) <= cfg.violation_tol and fc <= f)
                if ok:
                    q, f, V, accepted = qc, fc, Vc, True
                    break
            if not accepted:
                info["stop"] = "no_step"
                break
        robot.forward(q)
        e, _, parts, p, Jkp = self.residuals(t, src, tab, q_prev, need_jac=False)
        phi, marg, _, _ = self.constraints.rows(need_jac=False)
        _, rf = self.stick_rows(p, Jkp, anchors)
        info.update(parts)
        info["objective"] = float(e @ e)
        info["violation"] = float((marg - phi).max()) if len(phi) else -1.0
        info["stick_violation"] = float(np.abs(rf).max() - cfg.eps_stick) if len(rf) else -1.0
        info["valid"] = bool(info["violation"] <= cfg.valid_tol)
        return q, info

    # ------------------------------------------------------------------ finger yield
    def violating_hands(self, q, tol) -> set:
        """(robot, side) of every hand whose finger geoms are more than tol inside another geom (partner or self)."""
        robot, cons = self.robot, self.constraints
        m, d = robot.model, robot.data
        robot.forward(q)
        cd = np.linalg.norm(d.geom_xpos[cons.pairs[:, 0]] - d.geom_xpos[cons.pairs[:, 1]], axis=1)
        out = set()
        for a, b in cons.pairs[cd <= cons.pair_rsum]:
            ha, hb = self.finger_hand.get(int(m.geom_bodyid[a])), self.finger_hand.get(int(m.geom_bodyid[b]))
            if ha is None and hb is None:
                continue
            if mujoco.mj_geomDistance(m, d, int(a), int(b), 0.01, self._fromto) < -tol:
                out.update(h for h in (ha, hb) if h is not None)
        return out

    def _yield_fingers(self, t, src, q, info, acts, q_base, q_ref, held, iters, open_hand):
        """Re-solve the frame with the offending hands blended toward the open hand; keep the first feasible blend."""
        cfg = self.config
        alpha = np.zeros(4)
        bad = self.violating_hands(q, cfg.acceptance_tol)
        if not bad:
            return q, info, acts, alpha
        best = (info["violation"], q, info, acts, 0.0)
        for al in cfg.yield_alphas:
            ac = [x.copy() for x in acts]
            for r, side in bad:
                sl = slice(6 * side, 6 * side + 6)
                ac[r][sl] = (1 - al) * acts[r][sl] + al * open_hand[sl]
            qc, ic = self.solve_frame(t, src, self.robot.with_hands(q_base, *ac), q_ref, dict(held), iters)
            if ic["violation"] < best[0]:
                best = (ic["violation"], qc, ic, ac, al)
            if ic["violation"] <= cfg.acceptance_tol:
                break
        _, q, info, acts, al = best
        for r, side in bad:
            alpha[2 * r + side] = al
        return q, info, acts, alpha


def _config_dict(cfg: RhythmConfig) -> dict:
    from dataclasses import asdict
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()}
