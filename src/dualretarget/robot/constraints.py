"""Linearised floor and collision constraints shared by both retargeters.

Every active row is a signed distance ``phi`` (MuJoCo ``mj_geomDistance``, negative when penetrating), a lower bound
``margin`` and the row ``J`` of d(phi)/d(dq) over the 70 active coordinates, so that a step dq must satisfy
``phi + J dq >= margin``. Three kinds of rows are produced:

* floor (kind 0): each robot geom against the floor plane, the closest ``max_floor_rows`` per robot;
* inter-robot (kind 1): every geom of robot A against every geom of robot B;
* self (kind 2): pairs of one robot that are more than ``tree_exclude`` kinematic edges apart, minus pairs inside one
  hand (the fingers are inputs, so their relative motion is not a variable) and pairs that overlap in both rest poses.

A row is only built when the pair is within the activation distance (bounding-sphere prefilter first).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .model import PARTNER, PELVIS_HEIGHT, DualG1, tpose_joints

FLOOR, INTER, SELF = 0, 1, 2


@dataclass(frozen=True)
class ConstraintSettings:
    floor_activation: float          # m: a floor row is built when the geom is closer than this to the floor
    collision_activation: float      # m: same for robot-robot and self pairs
    floor_margin: float              # m: required floor clearance (negative allows that much penetration)
    collision_margin: float          # m: required robot-robot and self clearance
    max_floor_rows: int = 128        # per robot, closest first
    tree_exclude: int = 3            # self pairs at most this many kinematic edges apart are skipped
    rest_overlap_tol: float = 0.005  # self pairs deeper than (collision_margin - tol) in both rest poses are skipped


def tree_distance(model: mujoco.MjModel, b1: int, b2: int) -> int:
    """Number of kinematic-tree edges between two bodies."""
    def chain(b):
        out = [b]
        while b != 0:
            b = int(model.body_parentid[b])
            out.append(b)
        return out
    c1, c2 = chain(b1), chain(b2)
    s2 = {b: i for i, b in enumerate(c2)}
    for i, b in enumerate(c1):
        if b in s2:
            return i + s2[b]
    return 10 ** 6


def robot_collision_geoms(model: mujoco.MjModel, robot: int) -> np.ndarray:
    """Collision geoms (contype != 0) of robot 0 (A) or 1 (B, ``partner_*``), floor excluded."""
    out = []
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0 or not model.geom_contype[g]:
            continue
        if model.body(b).name.startswith(PARTNER) == (robot == 1):
            out.append(g)
    return np.array(out, int)


class GeometricConstraints:
    def __init__(self, robot: DualG1, settings: ConstraintSettings):
        self.robot, self.settings = robot, settings
        m = self.m = robot.model
        self.d = robot.data
        self.geoms = [robot_collision_geoms(m, 0), robot_collision_geoms(m, 1)]
        self.hand_roots = [[m.body(p + s + "_hand_base_link").id for s in ("L", "R")] for p in ("", PARTNER)]
        inter = np.array([(a, b) for a in self.geoms[0] for b in self.geoms[1]], np.int64)
        self.self_pairs, self.self_excluded = self._select_self_pairs()
        self.pairs = np.concatenate([inter, self.self_pairs])
        self.pair_kind = np.r_[np.full(len(inter), INTER), np.full(len(self.self_pairs), SELF)]
        self.pair_rsum = m.geom_rbound[self.pairs[:, 0]] + m.geom_rbound[self.pairs[:, 1]]
        # bounding boxes (geom frame) for the box prefilter; the floor test needs the floor to be the plane z = 0
        self._box_centre, self._box_half = m.geom_aabb[:, :3].copy(), m.geom_aabb[:, 3:].copy()
        f = robot.floor_geom
        self._floor_is_z0 = bool(m.geom_type[f] == mujoco.mjtGeom.mjGEOM_PLANE and m.geom_bodyid[f] == 0
                                 and np.allclose(m.geom_pos[f], 0.0) and np.allclose(m.geom_quat[f], [1, 0, 0, 0]))
        self._jacp = np.zeros((3, m.nv))
        self._jacp2 = np.zeros((3, m.nv))
        self._fromto = np.zeros(6)

    # ------------------------------------------------------------------ self-collision pair table
    def _subtree_root(self, b: int, roots) -> int:
        while b > 0:
            if b in roots:
                return b
            b = int(self.m.body_parentid[b])
        return -1

    def _select_self_pairs(self):
        m, d, robot, cfg = self.m, self.d, self.robot, self.settings
        excluded = dict(tree=0, same_hand=0, rest_overlap=[])
        saved = d.qpos.copy()
        rest = []
        for joints in (np.zeros(len(robot.joint_names)), tpose_joints(robot.joint_names)):
            robot.set_rest_pose(joints, root_b=(0., 0., PELVIS_HEIGHT))
            rest.append({})
            for gs in self.geoms:
                for x in range(len(gs)):
                    for y in range(x + 1, len(gs)):
                        a, b = int(gs[x]), int(gs[y])
                        if tree_distance(m, int(m.geom_bodyid[a]), int(m.geom_bodyid[b])) <= cfg.tree_exclude:
                            continue
                        rest[-1][(a, b)] = mujoco.mj_geomDistance(m, d, a, b, 0.05, None)
        out = []
        for r, gs in enumerate(self.geoms):
            for x in range(len(gs)):
                for y in range(x + 1, len(gs)):
                    a, b = int(gs[x]), int(gs[y])
                    ba, bb = int(m.geom_bodyid[a]), int(m.geom_bodyid[b])
                    if tree_distance(m, ba, bb) <= cfg.tree_exclude:
                        excluded["tree"] += 1
                        continue
                    ha, hb = self._subtree_root(ba, self.hand_roots[r]), self._subtree_root(bb, self.hand_roots[r])
                    if ha >= 0 and ha == hb:
                        excluded["same_hand"] += 1
                        continue
                    if all(pose[(a, b)] < cfg.collision_margin - cfg.rest_overlap_tol for pose in rest):
                        excluded["rest_overlap"].append((m.body(ba).name, m.body(bb).name, float(rest[0][(a, b)])))
                        continue
                    out.append((a, b))
        d.qpos[:] = saved
        mujoco.mj_forward(m, d)
        return np.array(out, np.int64), excluded

    # ------------------------------------------------------------------ prefilter
    # A geom lies inside its oriented bounding box, so the bounds below never exceed the true distance. A row is
    # built only when mj_geomDistance < activation, so skipping geoms and pairs whose bound already exceeds the
    # activation distance (with a small rounding guard) leaves the rows unchanged; it only saves distance queries.
    _GUARD = 1e-9

    def _boxes(self):
        """World centres (G, 3) and axes (G, 3, 3) of every geom's bounding box at the current state."""
        R = self.d.geom_xmat.reshape(-1, 3, 3)
        return self.d.geom_xpos + np.einsum("gab,gb->ga", R, self._box_centre), R

    def _floor_far(self, gs, centre, R) -> np.ndarray:
        """True for geoms certainly farther than the activation distance above the floor."""
        far = self.d.geom_xpos[gs, 2] - self.m.geom_rbound[gs] > self.settings.floor_activation
        if self._floor_is_z0:
            low = centre[gs, 2] - np.einsum("ki,ki->k", np.abs(R[gs, 2, :]), self._box_half[gs])
            far |= low > self.settings.floor_activation + self._GUARD
        return far

    def _pairs_near(self, centre, R) -> np.ndarray:
        """Mask of pairs that may be closer than the activation distance (sphere test, then box test)."""
        d, act = self.d, self.settings.collision_activation
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        near = np.linalg.norm(d.geom_xpos[a] - d.geom_xpos[b], axis=1) <= self.pair_rsum + act
        sel = np.nonzero(near)[0]
        if len(sel):
            ga, gb = a[sel], b[sel]
            v = centre[ga] - centre[gb]
            dist = np.linalg.norm(v, axis=1)
            u = v / np.maximum(dist, 1e-12)[:, None]
            reach_a = np.einsum("ki,ki->k", np.abs(np.einsum("kj,kji->ki", u, R[ga])), self._box_half[ga])
            reach_b = np.einsum("ki,ki->k", np.abs(np.einsum("kj,kji->ki", u, R[gb])), self._box_half[gb])
            near[sel[dist - reach_a - reach_b > act + self._GUARD]] = False
        return near

    # ------------------------------------------------------------------ rows
    def rows(self, need_jac: bool = True):
        """Active rows at the current ``data`` state: (phi, margin, J (k, 70) or None, kind)."""
        m, d, cfg, active = self.m, self.d, self.settings, self.robot.active
        phi, margin, rows, kind = [], [], [], []
        centre, R = self._boxes()
        for gs in self.geoms:
            cand = []
            for g in gs[~self._floor_far(gs, centre, R)]:
                dist = mujoco.mj_geomDistance(m, d, self.robot.floor_geom, int(g), cfg.floor_activation, self._fromto)
                if dist < cfg.floor_activation:
                    cand.append((dist, int(g), self._fromto[3:].copy()))
            cand.sort(key=lambda c: c[0])
            for dist, g, p in cand[:cfg.max_floor_rows]:
                phi.append(dist)
                margin.append(cfg.floor_margin)
                kind.append(FLOOR)
                if need_jac:
                    mujoco.mj_jac(m, d, self._jacp, None, p, int(m.geom_bodyid[g]))
                    rows.append(self._jacp[2, active].copy())
        near = self._pairs_near(centre, R)
        fromto, act = self._fromto, cfg.collision_activation
        for (a, b), k in zip(self.pairs[near].tolist(), self.pair_kind[near].tolist()):
            fromto[:] = 0
            dist = mujoco.mj_geomDistance(m, d, a, b, act, fromto)
            if dist >= act:
                continue
            ft = fromto.copy()
            p1, p2 = ft[:3], ft[3:]
            v = p1 - p2
            nv = math.sqrt(v.dot(v))                                  # = np.linalg.norm(v), without its overhead
            if nv > 1e-10:
                normal = (1.0 if dist >= 0 else -1.0) * v / nv        # separating direction from b towards a
            else:
                va = d.geom_xpos[a] - d.geom_xpos[b]
                normal = va / max(float(np.linalg.norm(va)), 1e-12)
            phi.append(dist)
            margin.append(cfg.collision_margin)
            kind.append(k)
            if need_jac:
                mujoco.mj_jac(m, d, self._jacp, None, p1, int(m.geom_bodyid[a]))
                mujoco.mj_jac(m, d, self._jacp2, None, p2, int(m.geom_bodyid[b]))
                rows.append((normal @ (self._jacp - self._jacp2))[active])
        phi, margin = np.array(phi), np.array(margin)
        J = np.array(rows).reshape(len(phi), len(active)) if need_jac else None
        return phi, margin, J, np.array(kind)

    def worst_excess(self) -> float:
        """max(margin - phi) over the active rows at the current state (-inf when no row is active)."""
        phi, margin, _, _ = self.rows(need_jac=False)
        return float((margin - phi).max()) if len(phi) else -np.inf
