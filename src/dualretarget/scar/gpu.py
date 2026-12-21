"""Experimental CUDA SCAR. Warp is imported only when constructing the backend."""

import copy

import numpy as np
import torch

from ..result import RetargetResult
from .solver import DIAGNOSTICS, SCAR
from .source import prepare_source


def _tensor(x, dtype=None):
    return torch.as_tensor(x, dtype=dtype, device="cuda")


def _mul(a, b):
    s, v = a[..., :1], a[..., 1:]
    t, u = b[..., :1], b[..., 1:]
    return torch.cat((s * t - (v * u).sum(-1, keepdim=True), s * u + t * v + torch.linalg.cross(v, u)), -1)


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1, keepdim=True)


class Geometry:
    """Shared model and persistent Warp workspace. One world per input trajectory."""

    def __init__(self, solver, batch):
        import mujoco_warp as mw
        import warp as wp

        self.wp, self.mw = wp, mw
        wp.init()
        self.batch = batch
        self.cfg = cfg = solver.config
        r = solver.robot
        self.floor_geom = r.floor_geom
        self.ids = _tensor(np.stack(r.q_ids))
        self.base = _tensor([0, r.partner_q])[:, None] + torch.arange(7, device="cuda")
        self.world = torch.arange(batch, device="cuda")[:, None]
        self.active = _tensor(r.active)
        m = copy.copy(r.model)
        m.opt.disableflags |= int(mw.DisableBit.MULTICCD)
        # Use gap rather than shape inflation. Warp adds the two gaps.
        m.geom_gap[:] = max(cfg.floor_activation, cfg.collision_activation) / 2
        self.model = model = mw.put_model(m)
        c = solver.constraints
        floor = np.concatenate(c.geoms)
        pairs = np.vstack((np.c_[np.full_like(floor, r.floor_geom), floor], c.pairs))
        key = np.full((m.ngeom, m.ngeom), -1, np.int32)
        a, b = pairs.T
        key[a, b] = key[b, a] = np.arange(len(a))
        self.key = _tensor(key)
        self.npairs = len(a)
        self.nfloor = tuple(map(len, c.geoms))
        # Filter the NxN broadphase table before CCD. Preserve Warp's geom-type ordering.
        geom = model.nxn_geom_pair_filtered
        pid = model.nxn_pairid_filtered
        i, j = geom.numpy().T
        keep = key[i, j] >= 0
        if len(np.unique(key[i[keep], j[keep]])) != len(a):
            raise RuntimeError("MuJoCo Warp broadphase omits a required SCAR pair")
        model.nxn_geom_pair_filtered = wp.array(geom.numpy()[keep], dtype=geom.dtype)
        model.nxn_pairid_filtered = wp.array(pid.numpy()[keep], dtype=pid.dtype)
        self.data = d = mw.make_data(m, nworld=batch, nconmax=768, nccdmax=768, njmax=1)
        self.geom_pos = wp.to_torch(d.geom_xpos)
        self.disabled = torch.zeros(batch, device="cuda")
        from .gpu_kinematics import Kinematics

        self.fk = Kinematics(m, d, batch, self.disabled)
        self.qpos = self.fk.q
        self.contacts = [
            wp.to_torch(v) for v in (d.contact.worldid, d.contact.geom, d.contact.dist, d.contact.pos, d.contact.frame)
        ]
        self.counters = [wp.to_torch(v) for v in (d.nacon, d.ncollision)]
        self.body = _tensor(m.geom_bodyid, torch.long)
        # DualG1 has free roots and hinge joints. Express their spatial velocities
        # about the world origin, independent of parallel subtree mass reductions.
        joint = m.dof_jntid[r.active]
        self.joint = _tensor(joint, torch.long)
        self.root_body = _tensor(m.jnt_bodyid[joint[[0, 35]]], torch.long)
        self.identity = torch.eye(3, device="cuda", dtype=torch.float64)
        self.anchor, self.axis = self.fk.anchor, self.fk.axis
        self.xpos, self.xmat = self.fk.pos, self.fk.mat
        ancestor = np.zeros((m.nbody, m.nbody), bool)
        for body in range(1, m.nbody):
            ancestor[body] = ancestor[m.body_parentid[body]]
            ancestor[body, body] = True
        self.mask = _tensor(ancestor[:, m.dof_bodyid[r.active]])[None, :, :, None]
        self.slot_body = _tensor(np.concatenate(solver.slots.body))
        self.local = _tensor(np.tile(solver.corr.local_pos, (2, 1)))
        self.normal = _tensor(np.tile(solver.corr.local_normal, (2, 1)))
        self.graph = None
        self.stream = wp.Stream()
        wp.synchronize()

    def integrate(self, q, dq):
        v = dq.view(-1, 2, 35)
        out = q.clone()
        out[:, self.ids] += v[..., 6:]
        root = q[:, self.base]
        a = v[..., 3:6]
        angle = _norm(a)
        rot = _mul(root[..., 3:], torch.cat(((angle / 2).cos(), a * (angle / 2).sin() / angle.clamp_min(1e-30)), -1))
        out[:, self.base] = torch.cat((root[..., :3] + v[..., :3], rot / _norm(rot)), -1)
        return out

    def tangent_diff(self, prev, q):
        a, b = prev[:, self.base], q[:, self.base]
        rot = _mul(torch.cat((a[..., 3:4], -a[..., 4:]), -1), b[..., 3:])
        v = rot[..., 1:]
        length = _norm(v)
        angle = 2 * torch.atan2(length, rot[..., :1])
        angle = torch.where(angle > np.pi, angle - 2 * np.pi, angle)
        return torch.cat(
            (b[..., :3] - a[..., :3], v * angle / length.clamp_min(1e-30), q[:, self.ids] - prev[:, self.ids]), -1
        ).flatten(1)

    def launch(self):
        """Called on a shared Warp/Torch stream, including during graph capture."""
        self.fk.bodies()
        self.collide()

    def collide(self):
        self.fk.geoms()
        self.mw.collision(self.model, self.data)

    def forward(self, q, need_jac=True, enabled=None):
        wp = self.wp
        self.qpos.copy_(q)
        if enabled is None:
            self.disabled.zero_()
        else:
            self.disabled.copy_(~enabled)
        stream = wp.stream_from_torch(torch.cuda.current_stream())
        self.stream.wait_stream(stream)
        with wp.ScopedStream(self.stream), torch.cuda.stream(wp.stream_to_torch(self.stream)):
            if self.graph is None:
                self.launch()
                with wp.ScopedCapture(force_module_load=False) as capture:
                    self.launch()
                self.graph = capture.graph
            else:
                wp.capture_launch(self.graph)
        stream.wait_stream(self.stream)
        self.pos, self.rot = self.xpos.double(), self.xmat.double()
        if need_jac:
            ang, lin = self.twists()
            self.ang = self.mask * ang[:, None]
            self.lin = self.mask * lin[:, None] + torch.linalg.cross(self.ang, self.pos[:, :, None])

    def twists(self):
        """Point velocity under a unit step is lin + ang cross world_position."""
        ang = self.axis[:, self.joint].double().view(self.batch, 2, 35, 3)
        ang[:, :, :3] = 0
        ang[:, :, 3:6] = self.xmat[:, self.root_body].double().transpose(-1, -2)
        ang = ang.flatten(1, 2)
        lin = torch.linalg.cross(self.anchor[:, self.joint].double(), ang)
        lin.view(self.batch, 2, 35, 3)[:, :, :3] = self.identity
        return ang, lin

    def point_jac(self, body, p):
        return self.lin[self.world, body] + torch.linalg.cross(
            self.ang[self.world, body], (p - self.pos[self.world, body]).unsqueeze(2)
        )

    def slots(self, ids, jac=False, normals=False):
        body = self.slot_body[ids]
        loc = self.normal if normals else self.local
        p = (self.rot[self.world, body] @ loc[ids].unsqueeze(-1)).squeeze(-1)
        if not normals:
            p = p + self.pos[self.world, body]
        if not jac:
            return p
        j = torch.linalg.cross(self.ang[self.world, body], p.unsqueeze(2)) if normals else self.point_jac(body, p)
        return p, j.mT

    def worst_excess(self):
        cfg = self.cfg
        n, candidates = torch.cat(self.counters).tolist()
        if max(n, candidates) >= self.data.naconmax:
            raise RuntimeError("Warp collision capacity reached")
        w, geom, dist = (v[:n] for v in self.contacts[:3])
        floor = (geom == self.floor_geom).any(1)
        phi = dist.double()
        v = torch.where(floor, cfg.floor_margin - phi, cfg.collision_margin - phi)
        valid = torch.where(
            floor, (phi < cfg.floor_activation) & (cfg.max_floor_rows > 0), phi < cfg.collision_activation
        )
        out = phi.new_full((self.batch,), -torch.inf)
        return out.scatter_reduce_(0, w.long(), v.masked_fill(~valid, -torch.inf), "amax")

    def rows(self, jac=True):
        """Closest contact per pair. Order by floor distance per robot then CPU pair index."""
        cfg, d = self.cfg, self.data
        n, candidates = torch.cat(self.counters).tolist()
        if max(n, candidates) >= d.naconmax:
            raise RuntimeError(f"Warp collision capacity reached ({n}, {candidates} of {d.naconmax})")
        world, geom, dist, point, frame = [v[:n] for v in self.contacts]
        world = world.long()
        idx = self.key[geom[:, 0], geom[:, 1]].long()
        nf = sum(self.nfloor)
        floor = idx < nf
        valid = (idx >= 0) & torch.where(floor, dist < cfg.floor_activation, dist < cfg.collision_activation)
        # Stable pairwise minimum handles multi-point floor contacts.
        key = world * self.npairs + idx
        order = dist.argsort(stable=True)
        order = order[key[order].argsort(stable=True)]
        first = torch.ones_like(valid)
        first[1:] = key[order[1:]] != key[order[:-1]]
        order = order[first & valid[order]]
        b = self.batch
        count = torch.zeros(b, device=dist.device, dtype=torch.long)
        count.scatter_add_(0, world[order], torch.ones_like(order))
        width = max(1, int(count.max()))
        table = torch.full((b, width), n, device=dist.device, dtype=torch.long)
        w = world[order]
        table[w, torch.arange(len(order), device=w.device) - (count.cumsum(0) - count)[w]] = order
        pad = table == n
        phi = torch.cat((dist.double(), dist.new_full((1,), torch.inf).double()))[table]
        ids = torch.cat((idx, idx.new_full((1,), self.npairs)))[table]
        floor = ids < nf
        # Floor rows are grouped by actor and sorted by signed distance.
        rank = torch.where(floor, phi.atan() + (ids >= self.nfloor[0]) * 4.0, ids.double() + 8.0)
        sort = torch.argsort(rank, dim=1, stable=True)
        ids, phi, table, floor, pad = (v.gather(1, sort) for v in (ids, phi, table, floor, pad))
        if cfg.max_floor_rows < max(self.nfloor):
            for l, h in ((0, self.nfloor[0]), (self.nfloor[0], nf)):
                group = (ids >= l) & (ids < h)
                pad |= group & (group.cumsum(1) > cfg.max_floor_rows)
            phi = phi.masked_fill(pad, torch.inf)
        margin = torch.where(floor, phi.new_tensor(cfg.floor_margin), phi.new_tensor(cfg.collision_margin))
        if not jac or not n:
            return phi, margin, phi.new_zeros(b, width, 70) if jac else None
        table = table.clamp_max(n - 1)
        a, b = self.body[geom[table]].unbind(-1)
        p = point[table].double()
        normal = frame[table, 0].double()
        # For separated convex pairs Warp may report the reverse witness
        # direction. Orient from geom1 to geom2 using their interior points.
        g1, g2 = geom[table].unbind(-1)
        direction = self.geom_pos[self.world, g2] - self.geom_pos[self.world, g1]
        reverse = (phi > 0) & ~floor & ((direction * normal).sum(-1) < 0)
        normal = torch.where(reverse[..., None], -normal, normal)
        # Both witnesses differ from
        # the midpoint along the normal, hence have identical projected moments.
        J = ((self.point_jac(b, p) - self.point_jac(a, p)) * normal.unsqueeze(2)).sum(-1)
        return phi, margin, J.masked_fill(pad.unsqueeze(-1), 0.0)


class _PreparedClip:
    """Only the pose subset is used after computing contact and context targets."""

    def __init__(self, src):
        self.pose_sets = src.pose_sets
        self.pose = [np.ascontiguousarray(src.slots[:, a][:, ids]) for a, ids in enumerate(src.pose_sets)]
        self.target_normals = src.target_normals
        self.w_pos, self.w_normal = src.w_pos, src.w_normal
        self.contacts, self.contexts = src.contacts, src.contexts
        self.support = src.support
        self.root_init, self.yaw_init = src.root_init, src.yaw_init
        self.metadata = dict(scale=src.scale, floor=src.floor, heights=list(src.heights), **src.stats)

    def __len__(self):
        return len(self.pose[0])


class Targets:
    """Pack short time blocks, keeping the full surface meshes off the GPU."""

    def __init__(self, solver, sources, start, stop):
        cfg = solver.config
        self.cfg = cfg
        self.n = len(solver.corr)
        B = len(sources)
        dims = (stop - start, B)
        C, X, K = cfg.contact_budget, cfg.context_budget, cfg.context_neighbours
        self.pose = []
        for a in range(2):
            ids = np.stack([s.pose_sets[a] for s in sources])
            w = np.sqrt(np.stack([[s.w_pos[a], s.w_normal[a]] for s in sources]))
            pos = np.zeros((*dims, ids.shape[1], 3))
            normal = np.zeros_like(pos)
            for i, s in enumerate(sources):
                n = max(0, min(stop, len(s)) - start)
                if isinstance(s, _PreparedClip):
                    pos[:n, i] = s.pose[a][start:stop]
                else:
                    pos[:n, i] = s.slots[start:stop, a][:, ids[i]]
                normal[:n, i] = s.target_normals[a][start:stop]
            self.pose.append((_tensor(ids + a * self.n, torch.long), _tensor(w), _tensor(pos), _tensor(normal)))
        ci = np.zeros((*dims, C, 2), np.int64)
        ct = np.zeros((*dims, C, 4))
        xi = np.zeros((*dims, X, K + 1), np.int64)
        xt = np.zeros((*dims, X, K + 4))
        support = np.zeros((*dims, 4), bool)
        counts = np.zeros((*dims, 2), np.int64)
        for i, s in enumerate(sources):
            for j, t in enumerate(range(start, min(len(s), stop))):
                c, x = s.contacts[t], s.contexts[t]
                counts[j, i] = len(c), len(x)
                support[j, i] = s.support[t].ravel()
                ci[j, i, : len(c), 0] = c.i
                ci[j, i, : len(c), 1] = c.j + self.n
                ct[j, i, : len(c), :3] = c.offset
                ct[j, i, : len(c), 3] = np.sqrt(cfg.lambda_contact * c.alpha)
                xi[j, i, : len(x), 0] = x.centre + x.actor * self.n
                xi[j, i, : len(x), 1:] = np.maximum(0, x.neighbours) + (1 - x.actor[:, None]) * self.n
                xt[j, i, : len(x), :3] = x.target
                xt[j, i, : len(x), 3] = np.sqrt(cfg.lambda_context * x.beta)
                xt[j, i, : len(x), 4:] = np.where(x.neighbours >= 0, x.omega, 0.0)
        self.ci, self.ct, self.xi, self.xt, self.support, self.counts = map(_tensor, (ci, ct, xi, xt, support, counts))
        feet = [sl + a * self.n for a in range(2) for sl in solver.corr.foot_slots]
        self.feet = _tensor(np.concatenate(feet), torch.long)[None].expand(B, -1)
        self.foot_id = _tensor(np.repeat(np.arange(4), list(map(len, feet))))
        self.foot_weight = _tensor(np.sqrt(cfg.lambda_foot / np.array(list(map(len, feet)))))[self.foot_id]
        self.eye = torch.eye(70, device="cuda", dtype=torch.float64)
        self.start = start

    def residuals(self, f, t, q, prev, anchors, jac=True):
        cfg = self.cfg
        es, js, costs = [], [], []
        B = len(q)

        def add(e, j, weight):
            es.append((e * weight[..., None]).flatten(1))
            if jac:
                js.append((j * weight[..., None, None]).reshape(B, -1, 70))

        def slot(ids, normals=False):
            v = f.slots(ids, jac, normals)
            return v if jac else (v, None)

        for ids, w, pos, normal in self.pose:
            p, j = slot(ids)
            add(p - pos[t], j, w[:, 0])
            p, j = slot(ids, True)
            add(p - normal[t], j, w[:, 1])
        costs.append(sum(e.square().sum(1) for e in es))
        c = self.ct[t]
        p, j = slot(self.ci[t].flatten(1))
        add(p[:, ::2] - p[:, 1::2] - c[..., :3], j[:, ::2] - j[:, 1::2] if jac else None, c[..., 3])
        costs.append(es[-1].square().sum(1))
        x = self.xt[t]
        p, j = slot(self.xi[t].flatten(1))
        shape = self.xi[t].shape
        p = p.reshape(*shape, 3)
        offset = p[:, :, 0] - (x[..., 4:, None] * p[:, :, 1:]).sum(2)
        if jac:
            j = j.reshape(*shape, 3, 70)
            j = j[:, :, 0] - (x[..., 4:, None, None] * j[:, :, 1:]).sum(2)
        add(offset - x[..., :3], j, x[..., 3])
        costs.append(es[-1].square().sum(1))
        if prev is not None:
            w = cfg.lambda_temporal**0.5 / cfg.dt
            es.append(w * f.tangent_diff(prev, q))
            if jac:
                js.append((w * self.eye).expand(B, -1, -1))
            costs.append(es[-1].square().sum(1))
        else:
            costs.append(q.new_zeros(B))
        p, j = slot(self.feet)
        add(p - anchors, j, self.foot_weight * self.support[t][:, self.foot_id])
        costs.append(es[-1].square().sum(1))
        return torch.cat(es, 1), torch.cat(js, 1) if jac else None, torch.stack(costs, 1)


class SCARGPU(SCAR):
    """Batched CUDA solver. The CPU model stays available for result diagnostics."""

    def __init__(self, smplx_model=None, config=None, correspondence=None, *, device="cuda", batch_size=256):
        if not torch.cuda.is_available():
            raise RuntimeError("SCARGPU requires CUDA-enabled PyTorch")
        super().__init__(smplx_model, config, correspondence, device=device, batch_size=batch_size)
        if device != "cuda":
            raise ValueError("SCARGPU requires device='cuda'")
        self.geometry = None
        self.qp_count = self.fallback_count = 0

    def prepare(self, pair, n_frames=None, start=0):
        if self.body is None:
            raise ValueError("SCARGPU needs the SMPL-X model")
        return prepare_source(
            self.body,
            self.corr,
            pair,
            pair.n_frames - start if n_frames is None else n_frames,
            self.config,
            start,
            device="cuda",
        )

    @staticmethod
    def _expand(value, n):
        return [value] * n if value is None or np.isscalar(value) else value

    def prepare_batch(self, pairs, n_frames=None, start=0):
        n = len(pairs)
        return [
            self.prepare(*args) for args in zip(pairs, self._expand(n_frames, n), self._expand(start, n), strict=True)
        ]

    def retarget_batch(self, pairs, n_frames=None, start=0, hands_list=None):
        n = len(pairs)
        lengths, starts = self._expand(n_frames, n), self._expand(start, n)
        hands_list = self._expand(hands_list, n)
        if any(len(seq) != n for seq in (lengths, starts, hands_list)):
            raise ValueError("Expected one length, start and hand sequence per pair")
        results = []
        for i in range(0, n, self.batch_size):
            sl = slice(i, i + self.batch_size)
            # Discard the two full 4096-point surfaces before preparing the next clip.
            sources = [
                _PreparedClip(self.prepare(p, count, offset))
                for p, count, offset in zip(pairs[sl], lengths[sl], starts[sl], strict=True)
            ]
            batch = self.solve_batch(sources, hands_list[sl])
            for r, p, src, offset in zip(batch, pairs[sl], sources, starts[sl], strict=True):
                r.metadata.update(
                    recording_id=p.recording_id,
                    start=offset,
                    **src.metadata,
                )
            results.extend(batch)
            del sources
        return results

    def solve(self, src, hands, callback=None):
        return self.solve_batch([src], [hands], callback=callback)[0]

    def solve_batch(self, sources, hands_list=None, *, callback=None):
        hands_list = self._expand(hands_list, len(sources))
        if len(hands_list) != len(sources):
            raise ValueError("Expected one hand sequence per source")
        if callback and len(sources) != 1:
            raise ValueError("Frame callbacks require one source")
        results = []
        for i in range(0, len(sources), self.batch_size):
            sl = slice(i, i + self.batch_size)
            results.extend(self._solve(sources[sl], hands_list[sl], callback))
        return results

    def _solve(self, sources, hands, callback):
        from .gpu_distance import robot_distances
        from .gpu_steps import Steps

        robot = self.robot
        B = len(sources)
        lengths = np.array(list(map(len, sources)))
        if lengths.min() < 1:
            raise ValueError("Empty SCAR source")
        if self.geometry is None or self.geometry.batch != B:
            self.geometry = None
            self.geometry = Geometry(self, B)
        hands = [np.tile(robot.hands.open_pose, (len(s), 2, 1)) if h is None else h for s, h in zip(sources, hands)]
        fingers = np.zeros((lengths.max(), B, 2, 24))
        for i, h in enumerate(hands):
            if h.shape != (lengths[i], 2, 12):
                raise ValueError("hands must have shape (frames, 2, 12)")
            fingers[: len(h), i] = robot.hands.expand(h)
        fingers = _tensor(fingers)
        stops = np.array(["max_iters", "small_step", "no_step", "qp_fail"])

        def diagnostic(row):
            return dict(
                zip(
                    DIAGNOSTICS,
                    [bool(row[0]), row[1], int(row[2]), stops[int(row[3])], *row[4:10], *map(int, row[10:])],
                    strict=True,
                )
            )

        def report(frame, row):
            callback(frame, diagnostic(row))

        block = 1 if callback else min(32, len(fingers))
        Q, log = Steps(self, sources, fingers, block).run(report if callback else None)
        # Exclude padded time steps and preserve the original per-clip frame order.
        poses = [Q[:n, i] for i, n in enumerate(lengths)]
        gaps = robot_distances(robot, np.concatenate(poses))
        distances = np.split(gaps, lengths.cumsum()[:-1])
        results = []
        for i, (q, h, dist) in enumerate(zip(poses, hands, distances, strict=True)):
            rows = [diagnostic(row) for row in log[:len(q), i]]
            diag = {k: np.array([row[k] for row in rows]) for k in DIAGNOSTICS}
            results.append(RetargetResult.from_solution(self.method, robot, q, h[:, 0], h[:, 1], diag, distances=dist))
        return results
