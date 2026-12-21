"""SCAR: surface contact-aware retargeting of two people onto two G1 + Inspire robots (OmniInteract Eq. 10, App. A.2).

    q*_t = argmin_{q in C_phy}  E_pose + lambda_c E_contact + lambda_n E_context + R_t

solved frame by frame by damped Gauss-Newton SQP. Each iteration solves one QP (Clarabel) in the 70 active tangent
coordinates with a trust region, joint limits, speed limits and slack-relaxed linearised floor / collision rows;
the step is then backtracked with OmniInteract's feasibility-first acceptance rule.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..human.interx import InterXPair
from ..human.smplx import SMPLXBody
from ..qp import solve_qp
from ..result import RetargetResult
from ..robot.constraints import ConstraintSettings, GeometricConstraints
from ..robot.model import DualG1
from .config import SCARConfig
from .correspondence import RobotSlots, SurfaceCorrespondence
from .source import SCARSource, prepare_source

FrameCallback = Callable[[int, dict], None]
DIAGNOSTICS = ("valid", "violation", "iters", "stop", "pose", "contact", "context", "temp", "foot", "objective",
               "n_contact", "n_context", "n_anchor_feet")


class SCAR:
    """Retarget an Inter-X recording with SCAR.

    >>> scar = SCAR(smplx_model="~/models/smplx")   # holds SMPLX_NEUTRAL.npz, SMPLX_MALE.npz, SMPLX_FEMALE.npz
    >>> result = scar.retarget(InterXPair.load("~/data/inter-x", "G005T002A011R002"))
    """

    method = "scar"

    def __new__(cls, *args, device="cpu", **kwargs):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if cls is SCAR and device == "cuda":
            from .gpu import SCARGPU
            cls = SCARGPU
        return super().__new__(cls)

    def __init__(self, smplx_model: str | Path | SMPLXBody | None = None, config: SCARConfig | None = None,
                 correspondence: SurfaceCorrespondence | None = None, *, device="cpu", batch_size=256):
        """``smplx_model``: the SMPL-X folder or SMPLX_NEUTRAL.npz in it (see ``SMPLXBody``), or a loaded
        ``SMPLXBody``. Needed to prepare sources from Inter-X."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device, self.batch_size = device, batch_size
        self.config = cfg = config or SCARConfig()
        if smplx_model is None or isinstance(smplx_model, SMPLXBody):
            self.body = smplx_model
        else:
            self.body = SMPLXBody(smplx_model)
        self.corr = correspondence or SurfaceCorrespondence.load()
        self.robot = DualG1()
        self.constraints = GeometricConstraints(self.robot, ConstraintSettings(
            floor_activation=cfg.floor_activation, collision_activation=cfg.collision_activation,
            floor_margin=cfg.floor_margin, collision_margin=cfg.collision_margin, max_floor_rows=cfg.max_floor_rows,
            tree_exclude=cfg.tree_exclude, rest_overlap_tol=cfg.acceptance_tol))
        self.slots = RobotSlots(self.robot, self.corr)
        self.nv = len(self.robot.active)
        self.vmax_dt = np.tile(np.r_[[cfg.max_root_linear_speed] * 3, [cfg.max_root_angular_speed] * 3,
                                     [cfg.max_joint_speed] * 29], 2) * cfg.dt

    # ------------------------------------------------------------------ public API
    def prepare(self, pair: InterXPair, n_frames: int | None = None, start: int = 0) -> SCARSource:
        if self.body is None:
            raise ValueError("SCAR needs the SMPL-X model to prepare a recording: SCAR(smplx_model=...)")
        n = pair.n_frames - start if n_frames is None else n_frames
        return prepare_source(self.body, self.corr, pair, n, self.config, start)

    def retarget(self, pair: InterXPair, n_frames: int | None = None, start: int = 0, hands: np.ndarray | None = None,
                 callback: FrameCallback | None = None) -> RetargetResult:
        """Retarget frames start .. start + n_frames - 1 (default: to the end of the recording).

        ``hands`` (T, 2, 12) are Inspire actuations used as inputs; by default both robots keep open hands, as in
        the paper.
        """
        src = self.prepare(pair, n_frames, start)
        if hands is None:
            hands = np.tile(self.robot.hands.open_pose, (len(src), 2, 1))
        result = self.solve(src, hands, callback)
        result.metadata.update(recording_id=pair.recording_id, start=start, scale=src.scale, floor=src.floor,
                               heights=list(src.heights), **src.stats)
        return result

    def solve(self, src: SCARSource, hands: np.ndarray, callback: FrameCallback | None = None) -> RetargetResult:
        """Solve all frames of a prepared source. ``hands`` is (T, 2, 12)."""
        cfg, robot = self.config, self.robot
        hand_a, hand_b = hands[:, 0], hands[:, 1]
        out = {k: [] for k in ("qpos",) + DIAGNOSTICS}
        q_prev, anchors = None, {}
        sup_prev = np.zeros((2, 2), bool)
        for t in range(len(src)):
            q0 = robot.standing_qpos(src.root_init, src.yaw_init) if t == 0 else q_prev.copy()
            q0 = robot.with_hands(q0, hand_a[t], hand_b[t])
            robot.forward(q0)
            # stance-foot anchors: recorded at each support onset from the frame initialisation, held while it lasts
            for a in (0, 1):
                for f in (0, 1):
                    if src.support[t, a, f] and not sup_prev[a, f]:
                        sl = self.corr.foot_slots[f]
                        anchors[(a, f)] = (self.slots.world(a, sl)[0].copy(), sl)
                    elif not src.support[t, a, f]:
                        anchors.pop((a, f), None)
            sup_prev = src.support[t].copy()
            q, info = self.solve_frame(t, src, q0, q_prev, anchors,
                                       cfg.iters_first_frame if t == 0 else cfg.iters_per_frame)
            info.update(n_contact=len(src.contacts[t]), n_context=len(src.contexts[t]), n_anchor_feet=len(anchors))
            out["qpos"].append(q.copy())
            for k in DIAGNOSTICS:
                out[k].append(info[k])
            q_prev = q
            if callback is not None:
                callback(t, info)
        return RetargetResult.from_solution(self.method, robot, np.array(out.pop("qpos")), hand_a, hand_b,
                                            {k: np.array(v) for k, v in out.items()})

    # ------------------------------------------------------------------ objective
    def residuals(self, t, src: SCARSource, q_prev, anchors, need_jac=True):
        """Weighted residual e (||e||^2 is the objective), its Jacobian J and per-term costs at the current state."""
        cfg, nv, slots = self.config, self.nv, self.slots
        es, Js, parts = [], [], {}
        C, X = src.contacts[t], src.contexts[t]
        # the slots each robot needs this frame, sorted: pose sets, contact endpoints, context centres and
        # neighbours, stance-foot anchors
        need = [[src.pose_sets[0], C.i], [src.pose_sets[1], C.j]]
        for a in (0, 1):
            mine = X.actor == a
            nb = X.neighbours[mine]
            need[a].append(X.centre[mine])
            need[1 - a].append(nb[nb >= 0])
        for (a, _), (_, sl) in anchors.items():
            need[a].append(sl)
        idx = [np.unique(np.concatenate([np.asarray(x, np.int64).ravel() for x in need[a]])) for a in (0, 1)]
        P, Nw = zip(*(slots.world(a, idx[a]) for a in (0, 1)))

        def row(a, ids):
            """Rows of robot a's arrays (P[a], Nw[a], JJ[a]) holding the given slot ids."""
            return np.searchsorted(idx[a], ids)

        if need_jac:
            Jp, Jr = slots.body_jacobians(np.concatenate([slots.body[a][idx[a]] for a in (0, 1)]))
            JJ = [slots.point_jacobians(a, idx[a], P[a], Jp, Jr) for a in (0, 1)]
        # 1. pose (Eq. 11): region-weighted slot positions and normals
        cost = 0.0
        for a in (0, 1):
            ps = src.pose_sets[a]
            k = row(a, ps)
            rp = np.sqrt(src.w_pos[a])[:, None] * (P[a][k] - src.slots[t, a, ps])
            rn = np.sqrt(src.w_normal[a])[:, None] * (Nw[a][k] - src.target_normals[a][t])
            es += [rp.ravel(), rn.ravel()]
            cost += float((rp ** 2).sum() + (rn ** 2).sum())
            if need_jac:
                Jn = slots.normal_jacobians(a, ps, Nw[a][k], Jr)
                Js.append((np.sqrt(src.w_pos[a])[:, None, None] * JJ[a][k]).reshape(-1, nv))
                Js.append((np.sqrt(src.w_normal[a])[:, None, None] * Jn).reshape(-1, nv))
        parts["pose"] = cost
        # 2. contact interface (Eqs. 12-13): preserve the demonstrated offset of every contact pair
        cost = 0.0
        if len(C.i):
            ki, kj = row(0, C.i), row(1, C.j)
            w = np.sqrt(cfg.lambda_contact * C.alpha)[:, None]
            r = w * ((P[0][ki] - P[1][kj]) - C.offset)
            es.append(r.ravel())
            cost = float((r ** 2).sum())
            if need_jac:
                Js.append((w[:, :, None] * (JJ[0][ki] - JJ[1][kj])).reshape(-1, nv))
        parts["contact"] = cost
        # 3. near-field context (Eqs. 14-17): Laplacian coordinates of each centre against the other body
        cost = 0.0
        if len(X.centre):
            m, K = X.neighbours.shape
            valid = X.neighbours >= 0                       # padding is trailing and has zero weight
            om = np.where(valid, X.omega, 0.0)
            centre, nbp = np.empty((m, 3)), np.zeros((m, K, 3))
            if need_jac:
                jcentre, nbj = np.empty((m, 3, nv)), np.zeros((m, K, 3, nv))
            for a in (0, 1):
                mine = X.actor == a
                centre[mine] = P[a][row(a, X.centre[mine])]
                sel = mine[:, None] & valid
                nbp[sel] = P[1 - a][row(1 - a, X.neighbours[sel])]
                if need_jac:
                    jcentre[mine] = JJ[a][row(a, X.centre[mine])]
                    nbj[sel] = JJ[1 - a][row(1 - a, X.neighbours[sel])]
            # sum over neighbours in their stored order, exactly as a running sum (padding adds exact zeros)
            acc = 0
            for k in range(K):
                acc = acc + om[:, k, None] * nbp[:, k]
            w = np.sqrt(cfg.lambda_context * X.beta)
            r = w[:, None] * ((centre - acc) - X.target)
            es.append(r.ravel())
            cost = float((r ** 2).sum())
            if need_jac:
                jacc = 0
                for k in range(K):
                    jacc = jacc + om[:, k, None, None] * nbj[:, k]
                Js.append((w[:, None, None] * (jcentre - jacc)).reshape(-1, nv))
        parts["context"] = cost
        # 4. temporal (Eq. 18), omitted at the first frame
        cost = 0.0
        if q_prev is not None:
            w = np.sqrt(cfg.lambda_temporal) / cfg.dt
            r = w * self.robot.tangent_diff(q_prev, self.robot.data.qpos)
            es.append(r)
            cost = float((r ** 2).sum())
            if need_jac:
                Js.append(w * np.eye(nv))
        parts["temp"] = cost
        # 5. stance foot (Eq. 19): sole slots stay where support began
        cost = 0.0
        for (a, _), (xbar, sl) in anchors.items():
            w = np.sqrt(cfg.lambda_foot / len(sl))
            k = row(a, sl)
            r = w * (P[a][k] - xbar)
            es.append(r.ravel())
            cost += float((r ** 2).sum())
            if need_jac:
                Js.append((w * JJ[a][k]).reshape(-1, nv))
        parts["foot"] = cost
        e = np.concatenate(es)
        J = np.concatenate(Js) if need_jac else None
        return e, J, parts

    # ------------------------------------------------------------------ constraints
    def violation(self, q, q_prev) -> float:
        """max(worst floor/collision excess, worst speed excess) at q (leaves the model at q)."""
        self.robot.forward(q)
        v = self.constraints.worst_excess()
        if q_prev is not None:
            v = max(v, float((np.abs(self.robot.tangent_diff(q_prev, q)) - self.vmax_dt).max()))
        return v

    # ------------------------------------------------------------------ SQP
    def solve_frame(self, t, src, q0, q_prev, anchors, iters):
        cfg, robot = self.config, self.robot
        q = q0.copy()
        robot.forward(q)
        info = dict(iters=0, stop="max_iters", qp_fail=0, accepted=0)
        V = self.violation(q, q_prev)
        e, _, _ = self.residuals(t, src, q_prev, anchors, need_jac=False)
        f = float(e @ e)
        for it in range(iters):
            robot.forward(q)
            e, J, _ = self.residuals(t, src, q_prev, anchors)
            phi, marg, Jg, _ = self.constraints.rows()
            feasible = V <= cfg.acceptance_tol
            dq = self.step(q, q_prev, e, J, phi, marg, Jg, feasible)
            info["iters"] = it + 1
            if dq is None:
                info["stop"] = "qp_fail"
                info["qp_fail"] += 1
                break
            if np.abs(dq).max() < cfg.step_tol:
                info["stop"] = "small_step"
                break
            accepted = False
            for z in cfg.step_sizes:
                qc = robot.integrate(q, z * dq)
                Vc = self.violation(qc, q_prev)
                ec, _, _ = self.residuals(t, src, q_prev, anchors, need_jac=False)
                fc = float(ec @ ec)
                if feasible:
                    ok = Vc <= cfg.acceptance_tol and fc <= f
                else:
                    ok = Vc < V - cfg.violation_tol or (abs(Vc - V) <= cfg.violation_tol and fc <= f)
                if ok:
                    q, V, f, accepted = qc, Vc, fc, True
                    info["accepted"] += 1
                    break
            if not accepted:
                info["stop"] = "no_step"
                break
        robot.forward(q)
        _, _, parts = self.residuals(t, src, q_prev, anchors, need_jac=False)
        info.update(parts)
        info["objective"] = f
        info["violation"] = V
        info["valid"] = bool(V <= cfg.acceptance_tol)
        return q, info

    def step(self, q, q_prev, e, J, phi, marg, Jg, feasible):
        """One QP: min 1/2 |e + J dq|^2 + mu/2 |dq|^2 + slack penalty, subject to the box and the geometric rows.

        Every active row may be relaxed by a slack xi >= 0; rows already within the acceptance envelope (all rows when
        the iterate is feasible) are additionally kept within ``envelope_tol`` of their bound without slack.
        """
        cfg, robot = self.config, self.robot
        n, k = self.nv, len(phi)
        lb, ub = np.full(n, -cfg.trust_region), np.full(n, cfg.trust_region)
        for r, qids in enumerate(robot.q_ids):
            jc = robot.joint_cols[r]
            lb[jc] = np.maximum(lb[jc], robot.j_lower - q[qids])
            ub[jc] = np.minimum(ub[jc], robot.j_upper - q[qids])
        if q_prev is not None:
            dprev = robot.tangent_diff(q_prev, q)
            lb = np.maximum(lb, -self.vmax_dt - dprev)
            ub = np.minimum(ub, self.vmax_dt - dprev)
        bad = lb > ub
        if bad.any():
            mid = 0.5 * (lb[bad] + ub[bad])
            lb[bad] = ub[bad] = mid
        P = np.zeros((n + k, n + k))
        P[:n, :n] = J.T @ J + cfg.damping * np.eye(n)
        P[n:, n:] = cfg.slack_weight * np.eye(k)
        c = np.zeros(n + k)
        c[:n] = J.T @ e
        A, b = [np.hstack([np.eye(n), np.zeros((n, k))]), np.hstack([-np.eye(n), np.zeros((n, k))])], [ub, -lb]
        if k:
            A.append(np.hstack([np.zeros((k, n)), -np.eye(k)]))                 # xi >= 0
            b.append(np.zeros(k))
            A.append(np.hstack([-Jg, -np.eye(k)]))                              # phi + J dq >= margin - xi
            b.append(phi - marg)
            protect = np.ones(k, bool) if feasible else (phi >= marg - cfg.envelope_tol)
            if protect.any():                                                   # phi + J dq >= margin - envelope
                A.append(np.hstack([-Jg[protect], np.zeros((int(protect.sum()), k))]))
                b.append(phi[protect] - marg[protect] + cfg.envelope_tol)
        x = solve_qp(P, c, np.vstack(A), np.concatenate(b))
        return None if x is None else np.clip(x[:n], lb, ub)
