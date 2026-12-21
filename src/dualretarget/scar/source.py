"""Per-recording SCAR targets, computed once from the human motion before the robot optimisation.

* standardised surface slots of both people (OmniInteract Eq. 8: one common scale, floor at z = 0);
* target robot surface normals, transported from the canonical correspondence by each slot's triangle rotation;
* the contact-interface set C_t of every frame (Eqs. 12-13), which needs frame order for its retention hysteresis;
* the near-field context set of every frame (Eqs. 14-17);
* foot support flags (App. A.2), the first-frame robot roots and headings.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..human.interx import InterXPair
from ..human.smplx import DT, REGIONS, SMPLXBody, gender_of, rodrigues, source_frames, standardize, to_canon
from ..robot.model import PELVIS_HEIGHT
from .config import SCARConfig
from .correspondence import SurfaceCorrespondence

RZ90 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])   # robot T-pose frame -> SMPL-X canonical frame
FOOT_JOINTS = (10, 11)                                             # SMPL-X left_foot, right_foot


@dataclass
class ContactSet:
    """Contact-interface pairs of one frame: slot i of person 1 against slot j of person 2."""
    i: np.ndarray
    j: np.ndarray
    offset: np.ndarray       # (k, 3) demonstrated offset h1_i - h2_j
    alpha: np.ndarray        # (k,) weights, sum 1
    distance: np.ndarray     # (k,) source distance |h1_i - h2_j|

    def __len__(self) -> int:
        return len(self.i)


@dataclass
class ContextSet:
    """Near-field context of one frame: centre slots on either person and their neighbours on the other person."""
    actor: np.ndarray        # (k,) person (0 or 1) of each centre
    centre: np.ndarray       # (k,) centre slot on that person
    neighbours: np.ndarray   # (k, K) slots on the other person, -1 padded
    omega: np.ndarray        # (k, K) neighbour weights (rows sum to 1, 0 on padding)
    beta: np.ndarray         # (k,) centre weights, sum 1
    target: np.ndarray       # (k, 3) source interaction coordinates L_h
    distance: np.ndarray     # (k,) centre distance to the other person

    def __len__(self) -> int:
        return len(self.centre)


@dataclass
class SCARSource:
    slots: np.ndarray                 # (T, 2, N, 3) standardised human surface slots
    target_normals: list              # per person (T, |pose set|, 3)
    pose_sets: list                   # per person, slot indices of the pose term
    w_pos: list                       # per person, region position weights of the pose slots
    w_normal: list                    # per person, region normal weights
    contacts: list                    # per frame ContactSet
    contexts: list                    # per frame ContextSet
    support: np.ndarray               # (T, 2 people, 2 feet) bool
    root_init: np.ndarray             # (2, 3) first-frame robot root positions
    yaw_init: np.ndarray              # (2,) first-frame headings
    scale: float                      # common human -> robot scale
    floor: float                      # source floor height (m, before scaling)
    heights: tuple[float, float]      # canonical mesh heights of the two people
    joints: np.ndarray                # (T, 2, 55, 3) standardised SMPL-X joints
    stats: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.slots)


def triangle_frames(V, faces):
    """Orthonormal frames [e1 e2 n] (..., F, 3, 3) of triangles ``faces`` of vertices V (..., nV, 3)."""
    a, b, c = V[..., faces[:, 0], :], V[..., faces[:, 1], :], V[..., faces[:, 2], :]
    e1 = b - a
    e1 = e1 / np.linalg.norm(e1, axis=-1, keepdims=True)
    n = np.cross(b - a, c - a)
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    e2 = np.cross(n, e1)
    return np.stack([e1, e2, n], -1)


def slots_from_vertices(V, faces, bary):
    """Barycentric surface points: V (..., nV, 3), faces (N, 3), bary (N, 3) -> (..., N, 3)."""
    return np.einsum("nk,...nkc->...nc", bary, V[..., faces, :])


def heading_yaw(root_orient_aa) -> float:
    """Yaw of the body's forward direction (SMPL-X +z of the root) in the canonical z-up frame."""
    R = rodrigues(torch.as_tensor(np.asarray(root_orient_aa, np.float64).reshape(1, 3)))[0].numpy()
    f = to_canon(R @ np.array([0., 0., 1.]))
    return float(np.arctan2(f[1], f[0]))


def build_contacts(h, region, config: SCARConfig, prev: ContactSet | None = None, *, nn=None):
    """C_t: directed nearest-neighbour pairs in both directions plus the previous frame's pairs.

    New pairs need distance <= tau_in, retained pairs <= tau_out. Pairs are grouped by region pair and taken round
    robin (closest first in each group) up to the budget. Returns the set and the nearest-neighbour queries.
    """
    H1, H2 = h[0], h[1]
    if nn is None:
        t1, t2 = cKDTree(H1), cKDTree(H2)
        bound = config.context_radius + 1e-6
        d12, nn12 = t2.query(H1, distance_upper_bound=bound)
        d21, nn21 = t1.query(H2, distance_upper_bound=bound)
    else:
        d12, nn12, d21, nn21 = nn
    tau_in, tau_out = config.tau_in, config.tau_out
    cand = {}
    for i in np.where(d12 <= tau_out)[0]:
        cand[(int(i), int(nn12[i]))] = float(d12[i])
    for j in np.where(d21 <= tau_out)[0]:
        cand[(int(nn21[j]), int(j))] = float(d21[j])
    retained = set() if prev is None else set(zip(prev.i.tolist(), prev.j.tolist()))
    for (i, j) in retained:
        cand.setdefault((i, j), float(np.linalg.norm(H1[i] - H2[j])))
    groups = {}
    for (i, j), ell in cand.items():
        limit = tau_out if (i, j) in retained else tau_in
        if ell <= limit:
            groups.setdefault((int(region[i]), int(region[j])), []).append((ell, i, j))
    for g in groups.values():
        g.sort()
    order = sorted(groups, key=lambda k: groups[k][0][0])
    sel, k = [], 0
    while len(sel) < config.contact_budget and any(k < len(groups[g]) for g in order):
        for g in order:
            if k < len(groups[g]) and len(sel) < config.contact_budget:
                sel.append(groups[g][k])
        k += 1
    nn = (d12, nn12, d21, nn21)
    if not sel:
        e = np.zeros(0, np.int64)
        return ContactSet(e, e, np.zeros((0, 3)), np.zeros(0), np.zeros(0)), nn
    ell = np.array([s[0] for s in sel])
    i = np.array([s[1] for s in sel])
    j = np.array([s[2] for s in sel])
    a = np.clip((tau_out - ell) / (tau_out - tau_in), 0.1, 1.0)
    return ContactSet(i, j, H1[i] - H2[j], a / a.sum(), ell), nn


def build_context(h, contacts: ContactSet, nn, neighbors, config: SCARConfig) -> ContextSet:
    """Near-field context: slots within r_n of the other person that are not contact endpoints, closest first."""
    d12, nn12, d21, nn21 = nn
    ell, nearest = (d12, d21), (nn12, nn21)
    endpoints = (set(contacts.i.tolist()), set(contacts.j.tolist()))
    R_N, SIGMA_N, K = config.context_radius, config.context_sigma, config.context_neighbours
    cands = []
    for a in (0, 1):
        for i in np.where(ell[a] <= R_N)[0]:
            if int(i) not in endpoints[a]:
                cands.append((float(ell[a][i]), a, int(i)))
    cands.sort()
    cands = cands[:config.context_budget]
    if not cands:
        e = np.zeros(0, np.int64)
        return ContextSet(e, e, np.zeros((0, K), np.int64), np.zeros((0, K)), np.zeros(0), np.zeros((0, 3)),
                          np.zeros(0))
    k = len(cands)
    actor = np.array([c[1] for c in cands])
    centre = np.array([c[2] for c in cands])
    ells = np.array([c[0] for c in cands])
    nbr = np.full((k, K), -1, np.int64)
    omega = np.zeros((k, K))
    L_h = np.zeros((k, 3))
    for r, (a, i) in enumerate(zip(actor, centre)):
        b = 1 - a
        js = int(nearest[a][i])
        ring = [js] + [int(x) for x in neighbors[js] if x >= 0]
        ring = np.array(sorted(set(ring)))
        dist = np.linalg.norm(h[b][ring] - h[a][i], axis=1)
        ok = dist <= R_N
        ring, dist = ring[ok], dist[ok]
        o = np.argsort(dist)[:K]
        ring, dist = ring[o], dist[o]
        w = np.exp(-dist ** 2 / (2 * SIGMA_N ** 2))
        w = w / w.sum()
        nbr[r, :len(ring)] = ring
        omega[r, :len(ring)] = w
        L_h[r] = h[a][i] - w @ h[b][ring]
    bt = np.exp(-ells ** 2 / (2 * R_N ** 2))
    return ContextSet(actor, centre, nbr, omega, bt / bt.sum(), L_h, ells)


def foot_support(joints, config: SCARConfig, dt: float = DT) -> np.ndarray:
    """(T, 2 people, 2 feet) support flags: foot joint low (relative to its clip minimum) and slow."""
    P = joints[:, :, FOOT_JOINTS, :]                              # (T, 2, 2, 3)
    zmin = P[..., 2].min(axis=(0, 2))                             # lowest foot-joint height per person over the clip
    speed = np.linalg.norm(np.gradient(P, dt, axis=0), axis=-1) if len(P) > 1 else np.zeros(P.shape[:-1])
    return (P[..., 2] - zmin[None, :, None] < config.support_height) & (speed < config.support_speed)


def prepare_source(body: SMPLXBody, corr: SurfaceCorrespondence, pair: InterXPair, n_frames: int,
                   config: SCARConfig | None = None, start: int = 0, *, device="cpu") -> SCARSource:
    """SCAR targets for 50 Hz frames start .. start + n_frames - 1 of a recording."""
    config = config or SCARConfig()
    if device == "cuda" and body.device != device:
        from copy import copy
        body = copy(body)
        body.device = device
    actors = [dict(p) for p in pair.smplx]
    if config.neutral_source_hands:               # SCAR's source decoding neutralises finger articulation (App. A.1)
        for act in actors:
            act["pose_lhand"] = np.zeros_like(act["pose_lhand"])
            act["pose_rhand"] = np.zeros_like(act["pose_rhand"])
    # Rest shape depends only on the actor. Reuse it for the floor, all
    # skinning chunks, triangle frames and initial pelvis height.
    rest = [body.shaped(a["betas"], gender_of(a)) for a in actors]
    canonical = [to_canon(v.numpy()) for v, _ in rest]
    heights = [float(np.ptp(v[:, 2])) for v in canonical]
    s = corr.h_robot / (0.5 * (heights[0] + heights[1]))          # Eq. 8: one scale for both people
    z0 = body.floor_height(actors, tensors=True, rest=rest) if device == "cuda" else body.floor_height(actors)
    faces = body.faces[corr.face]                                  # (N, 3) vertex ids of each slot's triangle
    n = n_frames
    shape = (n, 2, len(corr), 3)
    h = torch.empty(shape, dtype=torch.float64, device=device) if device == "cuda" else np.empty(shape)
    joints = np.empty((n, 2, 55, 3))
    n_hat, w_pos, w_nor = [], [], []
    root_init, yaw_init = np.zeros((2, 3)), np.zeros(2)
    for a, act in enumerate(actors):
        ps = corr.pose_sets[a]
        if device == "cuda":
            from .gpu_source import cuda_normals, cuda_surface
            h[:, a], Jt, triangles = cuda_surface(body, act, start, n, faces, corr.bary, ps, s, z0, rest[a])
        else:
            V, Jt = body.posed_window(act, start, n)
            V = standardize(V, s, z0)
            Jt = standardize(Jt, s, z0)
            h[:, a] = slots_from_vertices(V, faces, corr.bary)
            Ft = triangle_frames(V, faces[ps])
        joints[:, a] = Jt
        # target normals of the pose slots: n_hat = F_t F_0^T RZ90^T n_r0
        Vc = canonical[a]
        F0 = triangle_frames(Vc, faces[ps])
        nr0 = corr.robot_normal_world[ps]
        if device == "cuda":
            n_hat.append(cuda_normals(triangles, F0, nr0 @ RZ90))
        else:
            Rt = np.einsum("tkab,kcb->tkac", Ft, F0)
            n_hat.append(np.einsum("tkab,kb->tka", Rt, nr0 @ RZ90))
        weights = [config.region_weight(REGIONS[int(corr.region[i])]) for i in ps]
        w_pos.append(np.array([w[0] for w in weights], float))
        w_nor.append(np.array([w[1] for w in weights], float))
        # first-frame root: source pelvis, lifted by (robot standing pelvis - scaled actor standing pelvis)
        _, Js = rest[a]
        Jc = to_canon(Js.numpy())
        stand_pelvis = s * (Jc[0, 2] - Vc[:, 2].min())
        root_init[a] = Jt[0, 0] + np.array([0., 0., PELVIS_HEIGHT - stand_pelvis])
        i0, i1, w = source_frames(start, 1, len(act["trans"]))
        yaw_init[a] = heading_yaw(act["root_orient"][i0[0] if w[0] < 0.5 else i1[0]])
    contacts, contexts, prev = [], [], None
    if device == "cuda":
        from .gpu_source import cuda_contacts, cuda_context, cuda_nearest, unique_rings
        rings = unique_rings(corr.neighbors)
        # Keep the same device surfaces for both directed queries. The host
        # still needs one copy for contact hysteresis and the public slots.
        queries = cuda_nearest(h, config.context_radius)
        h = h.cpu().numpy()
    for t in range(n):
        if device == "cuda":
            nn = next(queries)
            c = cuda_contacts(h[t], corr.region, config, prev, nn)
            contexts.append(cuda_context(h[t], c, nn, rings, config))
        else:
            c, nn = build_contacts(h[t], corr.region, config, prev)
            contexts.append(build_context(h[t], c, nn, corr.neighbors, config))
        contacts.append(c)
        prev = c
    support = foot_support(joints, config)
    stats = dict(contact_frames=int(sum(len(c) > 0 for c in contacts)),
                 mean_contacts=float(np.mean([len(c) for c in contacts])),
                 mean_context=float(np.mean([len(c) for c in contexts])),
                 support_fraction=support.mean(axis=0).tolist())
    return SCARSource(slots=h, target_normals=n_hat, pose_sets=list(corr.pose_sets), w_pos=w_pos, w_normal=w_nor,
                      contacts=contacts, contexts=contexts, support=support, root_init=root_init, yaw_init=yaw_init,
                      scale=s, floor=z0, heights=(heights[0], heights[1]), joints=joints, stats=stats)
