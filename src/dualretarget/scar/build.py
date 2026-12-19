"""Build the SMPL-X <-> G1 surface correspondence (``dualretarget build-correspondence``, about 8 minutes on a CPU).

UMR (arXiv 2609.02134, Sec. III-B) learns an indexed correspondence between the aligned canonical T-pose point clouds
of human and robot: x^r_i = x^h_i + d_i, trained with a symmetric squared Chamfer term, a repulsion term over the K_r
nearest reconstructed points and an edge-smoothness term on a fixed geodesic graph of the human template (UMR Eqs. 2-5).
Instead of UMR's network (official code at github.com/hanyang9/UMR, not used here), the per-point deformation field
d (N x 3) is optimised directly with the same three losses, starting from a skeleton-guided initial deformation and
with a coarse-to-fine smoothness schedule. The result is projected onto the robot's exterior collision surface and
bound to the carrying link (OmniInteract App. A.1). Requires ``pip install dualretarget[build]`` (trimesh).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mujoco
import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull, cKDTree

from ..human.smplx import REGION_ID, REGIONS, SMPLXBody, to_canon
from ..robot.constraints import robot_collision_geoms
from ..robot.model import DualG1, single_robot_model, tpose_joints
from .correspondence import RUNTIME_KEYS
from .source import RZ90

N_SLOTS = 4096               # surface slots per person (OmniInteract App. A.1)
K_GRAPH = 8                  # geodesic graph degree (edge smoothness, and the ring used by the context term)
GEO_LIMIT = 0.10             # m, Dijkstra radius on the scaled template
K_REP = 8                    # repulsion neighbours (UMR K_r)
LAM_PRIOR = 0.05             # weak pull toward the skeleton-guided initial deformation (spacing^2 units)
BLEED = 0.05                 # validation: a mismatch within 5 cm along the bone of an expected link's joint is a bleed
INTERIOR_TOL = 1e-3          # a surface sample deeper than 1 mm inside another geom is interior
POSE_SLOTS_PER_REGION = 12
FOOT_ANCHORS = 8
FOOT_LINKS = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_GEOM_ID = {"left_ankle_roll_link": -1, "right_ankle_roll_link": -2}   # pseudo geoms for the visual foot hulls

# anatomical sanity map, used only to validate the result
EXPECTED = {
    "Torso": ("torso_link",), "Hips": ("pelvis", "hip_pitch", "hip_roll", "torso_link"), "Head": ("torso_link",),
    "Shoulder": ("torso_link", "shoulder_pitch", "shoulder_roll"),
    "UpperArm": ("shoulder_pitch", "shoulder_roll", "shoulder_yaw"), "Arm": ("shoulder_roll", "shoulder_yaw", "elbow"),
    "ForeArm": ("elbow", "wrist"), "Hand": ("wrist_yaw", "hand_base", "thumb", "index", "middle", "ring", "pinky"),
    "UpLeg": ("hip_pitch", "hip_roll", "hip_yaw", "pelvis", "knee"), "Leg": ("knee", "ankle"), "Foot": ("ankle",),
}
# SMPL-X joint indices
SPINE = dict(pelvis=0, spine1=3, spine2=6, spine3=9, neck=12, head=15)
SIDE = {"L": dict(hip=1, knee=4, ankle=7, foot=10, collar=13, shoulder=16, elbow=18, wrist=20, hand0=25),
        "R": dict(hip=2, knee=5, ankle=8, foot=11, collar=14, shoulder=17, elbow=19, wrist=21, hand0=40)}
FINGERS = ("index", "middle", "pinky", "ring", "thumb")       # SMPL-X hand joint order, 3 joints each
ROBOT_FINGER = {"index": ("index_proximal", "index_intermediate"), "middle": ("middle_proximal", "middle_intermediate"),
                "ring": ("ring_proximal", "ring_intermediate"), "pinky": ("pinky_proximal", "pinky_intermediate"),
                "thumb": ("thumb_proximal_base", "thumb_proximal", "thumb_intermediate", "thumb_distal")}


def _trimesh():
    try:
        import trimesh
    except ImportError as e:                                      # pragma: no cover
        raise ImportError("building the correspondence needs trimesh: pip install dualretarget[build]") from e
    return trimesh


# ---------------------------------------------------------------------- robot surface
def geom_hull_local(m, g):
    """Convex-hull triangle mesh of a collision geom in its local frame (MuJoCo collides meshes as convex hulls)."""
    trimesh = _trimesh()
    t, size = int(m.geom_type[g]), m.geom_size[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
        return trimesh.convex.convex_hull(v)
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return trimesh.creation.icosphere(subdivisions=4, radius=float(size[0]))
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return trimesh.creation.cylinder(radius=float(size[0]), height=2 * float(size[1]), sections=96)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return trimesh.creation.capsule(height=2 * float(size[1]), radius=float(size[0]), count=[48, 48])
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return trimesh.creation.box(extents=2 * size[:3])
    raise ValueError(f"unsupported geom type {t}")


def foot_visual_hulls():
    """Convex hull of the G1 visual foot mesh in each ankle_roll_link frame (the collision foot is four spheres)."""
    trimesh = _trimesh()
    vm = single_robot_model(visuals=True)
    out = {}
    for name in FOOT_LINKS:
        b = vm.body(name).id
        g = [k for k in range(vm.ngeom) if vm.geom_bodyid[k] == b and vm.geom_type[k] == mujoco.mjtGeom.mjGEOM_MESH][0]
        mid = int(vm.geom_dataid[g])
        v = vm.mesh_vert[vm.mesh_vertadr[mid]:vm.mesh_vertadr[mid] + vm.mesh_vertnum[mid]].astype(np.float64)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, vm.geom_quat[g])
        out[name] = trimesh.convex.convex_hull(v @ R.reshape(3, 3).T + vm.geom_pos[g])
    return out


class RobotSurface:
    """Exterior surface of robot A at the current pose: collision geometry, with visual hulls for the feet.

    A surface sample is exterior if it is not inside any other geom of the same robot.
    """

    def __init__(self, robot: DualG1, dense_n: int = 250_000, seed: int = 0):
        trimesh = _trimesh()
        m, d = robot.model, robot.data
        foot_bodies = {m.body(n).id for n in FOOT_GEOM_ID}
        self.geoms = np.array([g for g in robot_collision_geoms(m, 0) if int(m.geom_bodyid[g]) not in foot_bodies]
                              + list(FOOT_GEOM_ID.values()), int)
        self.geom_body, self.local = {}, {}
        for g in self.geoms:
            if g >= 0:
                self.local[g] = geom_hull_local(m, g)
                self.geom_body[g] = int(m.geom_bodyid[g])
        feet = foot_visual_hulls()
        for name, g in FOOT_GEOM_ID.items():
            self.local[g] = feet[name]
            self.geom_body[g] = m.body(name).id
        self.world, self.eq = {}, {}
        for g in self.geoms:
            if g >= 0:
                R, t = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
            else:
                b = self.geom_body[g]
                R, t = d.xmat[b].reshape(3, 3), d.xpos[b]
            w = self.local[g].copy()
            w.apply_transform(np.block([[R, t[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]]))
            self.world[g] = w
            self.eq[g] = ConvexHull(w.vertices).equations                  # n.x + b <= 0 inside
        rng = np.random.default_rng(seed)
        areas = np.array([self.world[g].area for g in self.geoms])
        counts = np.maximum(50, np.round(dense_n * areas / areas.sum()).astype(int))
        pts, nrm, gid = [], [], []
        for g, c in zip(self.geoms, counts):
            p, fi = trimesh.sample.sample_surface(self.world[g], int(c), seed=int(rng.integers(1 << 31)))
            pts.append(p)
            nrm.append(self.world[g].face_normals[fi])
            gid.append(np.full(len(p), g))
        pts, nrm, gid = np.concatenate(pts), np.concatenate(nrm), np.concatenate(gid)
        keep = np.ones(len(pts), bool)
        for g in self.geoms:
            c = self.world[g].vertices.mean(0)
            r = np.linalg.norm(self.world[g].vertices - c, axis=1).max()
            cand = np.where((gid != g) & (np.linalg.norm(pts - c, axis=1) < r))[0]
            if len(cand):
                depth = (pts[cand] @ self.eq[g][:, :3].T + self.eq[g][:, 3]).max(1)
                keep[cand[depth < -INTERIOR_TOL]] = False
        self.dense_pts, self.dense_nrm, self.dense_geom = pts[keep], nrm[keep], gid[keep]
        self.dense_tree = cKDTree(self.dense_pts)

    def is_exterior(self, p, g) -> bool:
        return all((self.eq[h][:, :3] @ p + self.eq[h][:, 3]).max() >= -INTERIOR_TOL for h in self.geoms if h != g)

    def project(self, q):
        """Closest exterior surface point to each query point: (points, normals, geom ids)."""
        trimesh = _trimesh()
        _, idx = self.dense_tree.query(q)
        g0 = self.dense_geom[idx]
        out_p, out_n = self.dense_pts[idx].copy(), self.dense_nrm[idx].copy()
        for g in np.unique(g0):
            sel = np.where(g0 == g)[0]
            cp, dist, tri = trimesh.proximity.closest_point(self.world[g], q[sel])
            for k, s in enumerate(sel):
                if self.is_exterior(cp[k], g) and dist[k] <= np.linalg.norm(q[s] - out_p[s]) + 1e-9:
                    out_p[s], out_n[s] = cp[k], self.world[g].face_normals[tri[k]]
        return out_p, out_n, g0

    def farthest_point_sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        P = self.dense_pts
        sel = [int(rng.integers(len(P)))]
        dist = np.linalg.norm(P - P[sel[0]], axis=1)
        for _ in range(n - 1):
            k = int(np.argmax(dist))
            sel.append(k)
            dist = np.minimum(dist, np.linalg.norm(P - P[k], axis=1))
        return np.array(sel)


def body_binding(robot: DualG1, points, normals, geoms, geom_body):
    """Positions and normals in the carrying link's frame: (link ids, local points, local normals)."""
    d = robot.data
    bodies = np.array([geom_body[int(g)] for g in geoms], int)
    lp, ln = np.empty_like(points), np.empty_like(normals)
    for b in np.unique(bodies):
        sel = bodies == b
        R, t = d.xmat[b].reshape(3, 3), d.xpos[b]
        lp[sel] = (points[sel] - t) @ R
        ln[sel] = normals[sel] @ R
    return bodies, lp, ln


# ---------------------------------------------------------------------- human template
def template_points(body: SMPLXBody, h_robot: float, seed: int = 0, dense: int = 200_000) -> dict:
    """Canonical template (betas 0) facing the robot's +x, scaled to the robot height; N FPS surface samples."""
    v, H = body.canonical(np.zeros(10))
    s0 = h_robot / H
    J = to_canon((body.J_regressor @ body.shaped(np.zeros(10))[0]).numpy())
    v = (v @ RZ90.T) * s0
    J = (J @ RZ90.T) * s0
    shift = np.array([-J[0, 0], -J[0, 1], -v[:, 2].min()])
    v, J = v + shift, J + shift
    F = body.faces[body.face_ok]
    fid_all = np.where(body.face_ok)[0]
    tri = v[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    f = rng.choice(len(F), dense, p=area / area.sum())
    r1, r2 = rng.random(dense), rng.random(dense)
    sq = np.sqrt(r1)
    bary = np.stack([1 - sq, sq * (1 - r2), sq * r2], 1)
    pts = np.einsum("nk,nkc->nc", bary, tri[f])
    sel = [int(rng.integers(dense))]
    dist = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for _ in range(N_SLOTS - 1):
        k = int(np.argmax(dist))
        sel.append(k)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[k], axis=1))
    sel = np.array(sel)
    return dict(v=v, J=J, scale=s0, shift=shift, face=fid_all[f[sel]], bary=bary[sel], pts=pts[sel])


def _polyline_at(P, f):
    """Point at arc-length fraction f along polyline P (k, 3)."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    c = np.r_[0, np.cumsum(seg)] / seg.sum()
    k = min(int(np.searchsorted(c, f, side="right")) - 1, len(seg) - 1)
    t = (f - c[k]) / max(c[k + 1] - c[k], 1e-12)
    return P[k] + t * (P[k + 1] - P[k])


def _tip(points, origin, direction):
    return points[np.argmax((points - origin) @ direction)]


def skeleton_targets(robot: DualG1, surf: RobotSurface, body: SMPLXBody, tp: dict):
    """Robot position for every SMPL-X joint (and finger tip) in the canonical T-pose.

    Limb joints map to the matching robot joint origins. The robot torso is one link, so spine1 maps to the torso
    origin, neck and head keep their human height offsets from the shoulders / top of the head, and spine2/3 are placed
    proportionally between spine1 and neck. Finger joints keep their arc-length fraction along the finger. Feet map to
    the robot foot at the human foot joint's fraction of foot length and height.
    """
    m, d = robot.model, robot.data
    J, v = tp["J"], tp["v"]
    X = lambda name: d.xpos[m.body(name).id].copy()  # noqa: E731
    T = np.full((55, 3), np.nan)
    tips_h, tips_r = {}, {}
    top_h, top_r = v[:, 2].max(), surf.dense_pts[:, 2].max()
    T[SPINE["pelvis"]] = X("pelvis")
    T[SPINE["spine1"]] = X("torso_link")
    sh_h = 0.5 * (J[16] + J[17])
    sh_r = 0.5 * (X("left_shoulder_roll_link") + X("right_shoulder_roll_link"))
    T[SPINE["neck"]] = [X("torso_link")[0], 0.0, sh_r[2] + (J[12, 2] - sh_h[2])]
    T[SPINE["head"]] = [X("torso_link")[0], 0.0, top_r - (top_h - J[15, 2])]
    for k in ("spine2", "spine3"):
        f = (J[SPINE[k], 2] - J[3, 2]) / (J[12, 2] - J[3, 2])
        T[SPINE[k]] = T[3] + f * (T[12] - T[3])
    dom = body.weights.numpy().argmax(1)
    for side, ix in SIDE.items():
        rb = "left_" if side == "L" else "right_"
        T[ix["hip"]] = X(rb + "hip_roll_link")
        T[ix["knee"]] = X(rb + "knee_link")
        T[ix["ankle"]] = X(rb + "ankle_pitch_link")
        T[ix["collar"]] = X(rb + "shoulder_pitch_link")
        T[ix["shoulder"]] = X(rb + "shoulder_roll_link")
        T[ix["elbow"]] = X(rb + "elbow_link")
        T[ix["wrist"]] = X(rb + "wrist_yaw_link")
        fr = surf.world[FOOT_GEOM_ID[rb + "ankle_roll_link"]].vertices
        fh = v[body.vertex_region == REGION_ID[side + "_Foot"]]
        fx = (J[ix["foot"], 0] - fh[:, 0].min()) / np.ptp(fh[:, 0])
        fz = (J[ix["foot"], 2] - fh[:, 2].min()) / np.ptp(fh[:, 2])
        T[ix["foot"]] = [fr[:, 0].min() + fx * np.ptp(fr[:, 0]), X(rb + "ankle_roll_link")[1],
                         fr[:, 2].min() + fz * np.ptp(fr[:, 2])]
        for fi, fname in enumerate(FINGERS):
            j1, j2, j3 = ix["hand0"] + 3 * fi + np.arange(3)
            tip_h = _tip(v[dom == j3], J[j3], J[j3] - J[j2])
            Ph = np.stack([J[j1], J[j2], J[j3], tip_h])
            links = [side + "_" + n for n in ROBOT_FINGER[fname]]
            Pr = [X(n) for n in links]
            last = m.body(links[-1]).id
            gl = [g for g in surf.geoms if surf.geom_body[g] == last]
            tip_r = _tip(np.concatenate([surf.world[g].vertices for g in gl]), Pr[-1], Pr[-1] - Pr[-2])
            Pr = np.stack(Pr + [tip_r])
            ch = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Ph, axis=0), axis=1))]
            ch /= ch[-1]
            for j, f in zip((j1, j2, j3), ch[:3]):
                T[j] = _polyline_at(Pr, f)
            tips_h[(side, fname)], tips_r[(side, fname)] = tip_h, tip_r
    for j in (22, 23, 24):                                     # jaw and eyes move with the head
        T[j] = T[15] + (J[j] - J[15])
    assert np.isfinite(T).all()
    return T, tips_h, tips_r


def bone_transforms(J, T, parents, tips_h, tips_r):
    """Per-joint maps x -> T_j + R_j S_j (x - J_j) taking each human bone onto its robot bone.

    R_j is the minimal rotation between the bone directions and S_j scales along the bone only. Leaves (head, jaw,
    eyes, feet) inherit their parent's map.
    """
    children = {j: [c for c in range(55) if parents[c] == j] for j in range(55)}
    prefer = {0: 3, 9: 12, 20: 25 + 3, 21: 40 + 3}
    M = np.zeros((55, 3, 3))
    for j in range(55):
        ch = children[j]
        if j in prefer:
            a, b = J[prefer[j]] - J[j], T[prefer[j]] - T[j]
        elif len(ch) == 1:
            a, b = J[ch[0]] - J[j], T[ch[0]] - T[j]
        else:
            a = b = None
            for (side, fname), th in tips_h.items():
                j3 = SIDE[side]["hand0"] + 3 * FINGERS.index(fname) + 2
                if j == j3:
                    a, b = th - J[j], tips_r[(side, fname)] - T[j]
        if a is None:
            continue
        la, lb = np.linalg.norm(a), np.linalg.norm(b)
        u, w = a / la, b / lb
        c, x = float(u @ w), np.cross(u, w)
        K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
        R = np.eye(3) + K + K @ K / (1 + c)
        S = np.eye(3) + (lb / la - 1) * np.outer(u, u)
        M[j] = R @ S
    for j in range(55):
        if not M[j].any():
            p = parents[j]
            while not M[p].any():
                p = parents[p]
            M[j] = M[p]
    return M


def skeleton_init(xh, W, J, T, M):
    """x0_i = sum_j W_ij (T_j + M_j (x_i - J_j)) for template samples xh (N, 3) with skinning weights W (N, 55)."""
    y = T[None] + np.einsum("jab,njb->nja", M, xh[:, None, :] - J[None])
    return np.einsum("nj,nja->na", W, y)


def geodesic_graph(body: SMPLXBody, v, face, bary, pts):
    """Symmetric K_GRAPH-nearest-neighbour graph of the samples under (estimated) mesh geodesic distance."""
    F = body.faces[body.face_ok]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    G = sp.coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(v), len(v))).tocsr()
    tri = body.faces[face]
    near = tri[np.arange(len(face)), bary.argmax(1)]                       # nearest template vertex per sample
    off = np.linalg.norm(pts - v[near], axis=1)
    D = dijkstra(G, indices=near, limit=GEO_LIMIT)
    geo = D[:, near] + off[None, :] + off[:, None]
    np.fill_diagonal(geo, np.inf)
    nbr = np.argsort(geo, axis=1)[:, :K_GRAPH]
    ok = np.isfinite(np.take_along_axis(geo, nbr, 1))
    edges = np.array(sorted({(min(i, j), max(i, j)) for i in range(len(face)) for j, o in zip(nbr[i], ok[i]) if o}))
    adj = [[] for _ in range(len(face))]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    return edges, adj


def learn_deformation(xh, xr, edges, h, d0, log=None, iters=(300, 300, 300, 300, 400),
                      lam_e=(30., 10., 3., 1., 0.3), lam_r=1.0, lam_0=LAM_PRIOR, threads=4):
    """Optimise the per-point deformation d with Chamfer + repulsion + edge smoothness (+ a weak prior), Adam."""
    torch.set_num_threads(threads)
    Xh, Xr = torch.tensor(xh, dtype=torch.float32), torch.tensor(xr, dtype=torch.float32)
    E, D0 = torch.tensor(edges, dtype=torch.long), torch.tensor(d0, dtype=torch.float32)
    d = D0.clone().requires_grad_(True)
    opt = torch.optim.Adam([d], lr=2e-3)
    r2 = h * h
    for stage, (n_it, le) in enumerate(zip(iters, lam_e)):
        for it in range(n_it):
            X = Xh + d
            C = torch.cdist(X, Xr)
            Lc = (C.min(1).values ** 2).mean() + (C.min(0).values ** 2).mean()
            if it % 25 == 0:
                with torch.no_grad():
                    Dself = torch.cdist(X, X)
                    Dself.fill_diagonal_(float("inf"))
                    nr = Dself.topk(K_REP, largest=False).indices
            Lr = torch.exp(-((X[:, None, :] - X[nr]) ** 2).sum(-1) / r2).mean()
            Le = (((d - D0)[E[:, 0]] - (d - D0)[E[:, 1]]) ** 2).sum(-1).mean()
            L0 = ((d - D0) ** 2).sum(-1).mean()
            loss = Lc / r2 + lam_r * Lr + le * Le / r2 + lam_0 * L0 / r2       # distances in units of spacing^2
            opt.zero_grad()
            loss.backward()
            opt.step()
        entry = dict(stage=stage, lam_e=le, chamfer_cm=float(torch.sqrt(Lc / 2)) * 100, repulsion=float(Lr),
                     edge_cm=float(torch.sqrt(Le)) * 100, prior_cm=float(torch.sqrt(L0)) * 100)
        if log is not None:
            log.append(entry)
        print(entry, flush=True)
    return (Xh + d).detach().numpy()


def anatomical(region: str, body: str) -> bool:
    if region.startswith("L_") and (body.startswith("right_") or body.startswith("R_")):
        return False
    if region.startswith("R_") and (body.startswith("left_") or body.startswith("L_")):
        return False
    return any(k in body for k in EXPECTED[region.split("_", 1)[-1]])


def boundary_errors(robot: DualG1, region, bodies, p, ana):
    """Axial distance of each mismatched slot from the joint between its link and an adjacent expected link."""
    m, d = robot.model, robot.data
    gross = np.zeros(len(p), bool)
    jdist = np.full(len(p), np.nan)
    for i in np.where(~ana)[0]:
        b = int(bodies[i])
        rname = REGIONS[region[i]]
        cands = []
        par = int(m.body_parentid[b])
        if par > 0 and anatomical(rname, m.body(par).name):
            cands.append((b, par))
        for c in range(1, m.nbody):
            if int(m.body_parentid[c]) == b and anatomical(rname, m.body(c).name):
                cands.append((c, b))
        best = np.inf
        for c, pa in cands:
            u = d.xpos[c] - d.xpos[pa]
            nu = np.linalg.norm(u)
            ax = abs((p[i] - d.xpos[c]) @ (u / nu)) if nu > 1e-6 else np.linalg.norm(p[i] - d.xpos[c])
            best = min(best, ax)
        jdist[i] = best
        gross[i] = best > BLEED
    return gross, jdist


# ---------------------------------------------------------------------- main
def build_correspondence(smplx_model: str | Path, out: str | Path, threads: int = 4) -> dict:
    """Build the correspondence table and write it (runtime arrays only) to ``out``; returns a validation report."""
    t0 = time.time()
    robot = DualG1()
    robot.set_rest_pose(tpose_joints(robot.joint_names))
    surf = RobotSurface(robot, dense_n=250_000)
    h_robot = float(surf.dense_pts[:, 2].max() - surf.dense_pts[:, 2].min())
    body = SMPLXBody(smplx_model)
    tp = template_points(body, h_robot)
    zr = float(surf.dense_pts[:, 2].min())                      # stand the template on the robot's soles
    for k in ("pts", "v", "J"):
        tp[k][:, 2] += zr
    region = body.vertex_region[body.faces[tp["face"], :][np.arange(N_SLOTS), tp["bary"].argmax(1)]]
    edges, adj = geodesic_graph(body, tp["v"], tp["face"], tp["bary"], tp["pts"])
    xr = surf.dense_pts[surf.farthest_point_sample(N_SLOTS)]
    h = float(np.median(cKDTree(xr).query(xr, 2)[0][:, 1]))
    print(f"robot height {h_robot:.4f} m, template scale {tp['scale']:.4f}, spacing {h * 100:.2f} cm, "
          f"edges {len(edges)}", flush=True)
    Tj, tips_h, tips_r = skeleton_targets(robot, surf, body, tp)
    M = bone_transforms(tp["J"], Tj, body.parents, tips_h, tips_r)
    Wv = body.weights.numpy().astype(np.float64)
    W = np.einsum("nk,nkj->nj", tp["bary"], Wv[body.faces[tp["face"]]])
    x0 = skeleton_init(tp["pts"], W, tp["J"], Tj, M)
    log = []
    xhat = learn_deformation(tp["pts"], xr, edges, h, x0 - tp["pts"], log, threads=threads)
    p, n, g = surf.project(xhat)
    bodies, lp, ln = body_binding(robot, p, n, g, surf.geom_body)
    names = np.array([robot.model.body(int(b)).name for b in bodies])
    # pose subsets (<= 12 slots per region; seeds 0 and 1 for the two people) and sole anchors
    pose_sets = []
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        sel = []
        for r in range(len(REGIONS)):
            idx = np.where(region == r)[0]
            if len(idx):
                sel.extend(rng.choice(idx, min(POSE_SLOTS_PER_REGION, len(idx)), replace=False).tolist())
        pose_sets.append(np.array(sorted(sel)))
    foot = {}
    for side in ("L", "R"):
        rid = REGION_ID[side + "_Foot"]
        idx = np.where((region == rid) & np.char.endswith(names, "ankle_roll_link") & (n[:, 2] < -0.7))[0]
        if len(idx) < FOOT_ANCHORS:                             # fall back to the lowest foot slots
            idx = np.where(region == rid)[0]
            idx = idx[np.argsort(p[idx, 2])[:24]]
        sel = [int(idx[0])]
        while len(sel) < min(FOOT_ANCHORS, len(idx)):
            dmin = np.min(np.linalg.norm(p[idx][:, None, :2] - p[sel][None, :, :2], axis=-1), axis=1)
            sel.append(int(idx[int(np.argmax(dmin))]))
        foot[side] = np.array(sel)
    nbr = np.full((N_SLOTS, max(len(a) for a in adj)), -1, np.int64)
    for i, a in enumerate(adj):
        nbr[i, :len(a)] = a
    arrays = dict(face=tp["face"], bary=tp["bary"], region=region, body_name=names, local_pos=lp, local_normal=ln,
                  robot_normal_world=n, neighbors=nbr, pose_set_1=pose_sets[0], pose_set_2=pose_sets[1],
                  foot_L=foot["L"], foot_R=foot["R"], h_robot=h_robot)
    assert set(arrays) == set(RUNTIME_KEYS)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    # validation
    ana = np.array([anatomical(REGIONS[r], nm) for r, nm in zip(region, names)])
    gross, _ = boundary_errors(robot, region, bodies, p, ana)
    rob_to_rec = cKDTree(xhat).query(xr)[0]
    report = dict(slots=N_SLOTS, h_robot=h_robot, template_scale=tp["scale"], spacing_cm=h * 100, edges=int(len(edges)),
                  anatomical_fraction=float(ana.mean()), gross_errors=int(gross.sum()),
                  projection_err_cm_median=float(np.median(np.linalg.norm(p - xhat, axis=1)) * 100),
                  coverage_cm_median=float(np.median(rob_to_rec) * 100), log=log, seconds=time.time() - t0)
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    return report
