"""CUDA graph scheduler for independent, sequential SCAR solves."""

import numpy as np
import torch
import warp as wp

from .gpu import Targets, _tensor
from .gpu_objective import Objective
from .gpu_qp import recover, solve_batch
from .gpu_rows import packed_rows, resolve_floor_ties


class Steps:
    """Each world visits either its next frame start or one backtracking candidate.

    A successful trial already has the kinematics, witnesses and residuals for
    the next QP. Reuse those and let rejected worlds try a smaller step. Split
    the graph before committing so an overflow can be retried and KKT failures
    can be solved by Clarabel without changing any other world.
    """

    def __init__(self, solver, sources, fingers, block):
        self.f = solver.geometry
        self.cfg = solver.config
        self.solver, self.sources = solver, sources
        self.fingers = fingers
        self.block = block
        self.b = b = len(sources)
        self.width = 96
        self.graphs = None
        self.world = torch.arange(b, device="cuda")
        self.frame = torch.zeros_like(self.world)
        self.length = _tensor(list(map(len, sources)))
        self.start = torch.zeros(1, device="cuda", dtype=torch.long)
        self.iters = torch.zeros_like(self.world)
        self.halves = torch.zeros_like(self.world)
        self.scales = _tensor(self.cfg.step_sizes or [0.0], torch.float64)
        self.stats = torch.zeros(2, device="cuda", dtype=torch.long)
        r = solver.robot
        self.q = _tensor(np.stack([r.standing_qpos(s.root_init, s.yaw_init) for s in sources]))
        self.prev = self.q.clone()
        self.dq = self.q.new_zeros(b, 70)
        self.parts = self.q.new_zeros(b, 5)
        self.v = self.q.new_zeros(b)
        self.limits = _tensor(solver.vmax_dt)
        self.cols = _tensor(np.stack(r.joint_cols))
        self.hands = _tensor(np.stack(r.hand_q))
        self.lower, self.upper = _tensor(r.j_lower), _tensor(r.j_upper)
        self.support = torch.zeros(b, 4, device="cuda", dtype=torch.bool)
        self.anchors = self.q.new_zeros(b, 2 * sum(map(len, solver.corr.foot_slots)), 3)
        # The extra row is a sink for unfinished/retired worlds.
        self.trajectory = self.q.new_empty(block + 1, b, r.nq)
        self.logs = self.q.new_empty(block + 1, b, 13)
        self.obj = None

    def bind(self, start):
        t = Targets(self.solver, self.sources, start, start + self.block)
        if self.obj is None:
            self.obj = Objective(self.f, t)
            self.obj.bind(t)
            self.flags, self.counts = t.support, t.counts
            self.foot_id = t.foot_id
        else:
            self.obj.bind(t)
            self.flags.copy_(t.support)
            self.counts.copy_(t.counts)
        self.start.fill_(start)
        self.frame.zero_()

    def propose(self):
        cfg, f = self.cfg, self.f
        t = self.frame.clamp_max(self.block - 1)
        frame = self.start + t
        live = (self.frame < self.block) & (frame < self.length)
        initial = self.iters == 0
        temporal = frame > 0
        step = self.scales[self.halves]
        trial = f.integrate(self.q, step[:, None] * self.dq)
        trial = torch.where(initial[:, None], self.q, trial)
        trial[:, self.hands] = self.fingers[frame.clamp_max(len(self.fingers) - 1), self.world]
        f.qpos.copy_(trial)
        f.fk.bodies()
        delta = torch.where(temporal[:, None], f.tangent_diff(self.prev, trial), 0.0)
        f.pos, f.rot = f.xpos.double(), f.xmat.double()
        flags = self.flags[t, self.world]
        onset = (live & initial)[:, None] & flags & ~self.support
        foot = f.slots(self.obj.feet[None].expand(self.b, -1))
        anchors = torch.where(onset[:, self.foot_id, None], foot, self.anchors)
        terms = self.obj.evaluate(t * self.b + self.world, live, anchors, delta)
        improves = terms.sum(1) <= self.parts.sum(1)
        # A feasible state's line search cannot accept a higher cost, regardless
        # of its contacts. Infeasible states still need the full violation test.
        check = live & (initial | improves | (self.v > cfg.acceptance_tol))
        f.disabled.copy_(~check)
        f.collide()
        ang, lin = f.twists()
        rhs, jac, counts, ties = packed_rows(f, check, ang, lin, self.obj.mask, self.width)
        v = torch.maximum(rhs.amax(1), (delta.abs() - self.limits).amax(1).masked_fill(~temporal, -torch.inf))
        ok = check & (initial | torch.where(
            self.v <= cfg.acceptance_tol,
            (v <= cfg.acceptance_tol) & improves,
            (v < self.v - cfg.violation_tol) | ((v - self.v).abs() <= cfg.violation_tol) & improves,
        ))
        budget = torch.where(temporal, cfg.iters_per_frame, cfg.iters_first_frame)
        solve = ok & (self.iters < budget)
        H, g = self.obj.equations(ang, lin, delta, temporal, solve)
        lb, ub = torch.full_like(g, -cfg.trust_region), torch.full_like(g, cfg.trust_region)
        joints = trial[:, f.ids]
        lb[:, self.cols] = torch.maximum(lb[:, self.cols], self.lower - joints)
        ub[:, self.cols] = torch.minimum(ub[:, self.cols], self.upper - joints)
        lb = torch.where(temporal[:, None], torch.maximum(lb, -self.limits - delta), lb)
        ub = torch.where(temporal[:, None], torch.minimum(ub, self.limits - delta), ub)
        mid = (lb + ub) * 0.5
        lb, ub = torch.where(lb > ub, mid, lb), torch.where(lb > ub, mid, ub)
        protect = (v <= cfg.acceptance_tol)[:, None] | (rhs <= cfg.envelope_tol)
        self.problem = H, g, lb, ub, jac, rhs, protect
        self.step, self.failed, self.fallback, _ = solve_batch(
            *self.problem, solve, cfg.slack_weight, cfg.envelope_tol, defer=True
        )
        self.pending = t, live, initial, trial, flags, anchors, terms, v, ok, solve
        self.ties = ties.masked_fill(~solve[:, None], -1)
        self.status = torch.stack((
            live.any().int(), counts.max(), f.counters[0][0], f.counters[1][0], self.fallback.any().int(),
            (self.ties >= 0).any().int(),
        ))

    def resolve_ties(self):
        # The ambiguous witness changes only J. Re-solve the affected worlds
        # before committing, using the same bounds, tolerances and KKT checks.
        trial = self.pending[3]
        worlds = resolve_floor_ties(self.solver, trial, self.ties, self.problem[4])
        step, failed, fallback, _ = solve_batch(
            *(p[worlds] for p in self.problem), self.pending[-1][worlds],
            self.cfg.slack_weight, self.cfg.envelope_tol, defer=True,
        )
        self.step[worlds] = step
        self.failed[worlds] = failed
        self.fallback[worlds] = fallback

    def commit(self):
        cfg = self.cfg
        t, live, initial, trial, flags, anchors, terms, v, ok, solve = self.pending
        self.stats.add_(torch.stack((solve.sum(), self.fallback.sum())))
        self.q.copy_(torch.where(ok[:, None], trial, self.q))
        self.v.copy_(torch.where(ok, v, self.v))
        self.parts.copy_(torch.where(ok[:, None], terms, self.parts))
        self.anchors.copy_(anchors)
        self.support.copy_(torch.where((initial & live)[:, None], flags, self.support))
        self.dq.copy_(torch.where(solve[:, None], self.step, self.dq))
        self.iters.add_(solve)
        small = solve & (self.step.abs().amax(1) < cfg.step_tol)
        rejected = live & ~ok
        exhausted = (rejected & (self.halves + 1 >= cfg.backtracking_steps)) | (solve & (cfg.backtracking_steps == 0))
        done = (ok & ~solve) | exhausted | small | self.failed
        stop = torch.where(self.failed, 3, torch.where(small, 1, torch.where(exhausted, 2, 0)))
        self.prev.copy_(torch.where(done[:, None], self.q, self.prev))
        diag = torch.cat((
            torch.stack((self.v <= cfg.acceptance_tol, self.v, self.iters, stop), 1),
            self.parts, self.parts.sum(1, keepdim=True), self.counts[t, self.world], flags.sum(1, keepdim=True),
        ), 1)
        dst = torch.where(done, self.frame, self.block)
        self.trajectory[dst, self.world] = self.q
        self.logs[dst, self.world] = diag
        self.frame.add_(done)
        self.halves.copy_(torch.where(rejected & ~done, self.halves + 1, 0))
        self.iters.masked_fill_(done, 0)

    def capture(self):
        # Warm-up does not commit a step. No state changes until capacity and
        # KKT have been checked after a replay.
        self.propose()
        graphs = []
        for fn in (self.propose, self.commit):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                with wp.ScopedCapture(external=True, force_module_load=False):
                    fn()
            finally:
                graph.capture_end()
            graphs.append(graph)
        self.graphs = graphs

    def run(self, callback):
        stream = wp.stream_to_torch(self.f.stream)
        stream.wait_stream(torch.cuda.current_stream())
        out, logs = [], []
        with torch.cuda.stream(stream), wp.ScopedStream(self.f.stream):
            for start in range(0, len(self.fingers), self.block):
                self.bind(start)
                while True:
                    if self.graphs is None:
                        self.capture()
                    propose, commit = self.graphs
                    propose.replay()
                    live, nrows, ncon, ncand, fallback, tied = self.status.tolist()
                    if max(ncon, ncand) >= self.f.data.naconmax:
                        raise RuntimeError("Warp collision capacity reached")
                    if not live:
                        break
                    if nrows > self.width:
                        self.width = ((nrows + 31) // 32) * 32
                        self.graphs = None
                        continue
                    if tied:
                        self.resolve_ties()
                        fallback = self.fallback.any().item()
                    if fallback:
                        recover(self.step, self.failed, self.fallback, *self.problem,
                                self.cfg.slack_weight, self.cfg.envelope_tol)
                    commit.replay()
                n = min(len(self.fingers) - start, self.block)
                out.append(self.trajectory[:n].cpu().numpy())
                logs.append(self.logs[:n].cpu().numpy())
                if callback:
                    callback(start, logs[-1][0, 0])
            n, fallback = self.stats.tolist()
        torch.cuda.current_stream().wait_stream(stream)
        self.solver.qp_count += n
        self.solver.fallback_count += fallback
        return np.concatenate(out), np.concatenate(logs)
