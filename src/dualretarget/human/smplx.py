"""SMPL-X body surface: linear blend skinning of the full mesh, body-part regions and frame conventions.

Conventions
- SMPL-X is y-up. The canonical frame used everywhere else is z-up: (x, y, z) -> (x, -z, y), a proper rotation.
- Source motions are sampled at 120 Hz (Inter-X). Output frame f is at time f * 0.02 s (50 Hz) and is linearly
  interpolated between the two neighbouring source frames.
- Only the first 10 shape coefficients are used. Hand poses are absolute finger rotations (``flat_hand_mean``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

SOURCE_HZ = 120.0
DT = 0.02                    # output frame period (50 Hz)

# 19 body regions (OmniInteract / UMR Table 5 names). Left and right are separate regions.
REGIONS = ("Torso", "Hips", "Head",
           "L_Hand", "R_Hand", "L_Foot", "R_Foot",
           "L_Arm", "R_Arm", "L_ForeArm", "R_ForeArm", "L_UpLeg", "R_UpLeg", "L_Leg", "R_Leg",
           "L_Shoulder", "R_Shoulder", "L_UpperArm", "R_UpperArm")
REGION_ID = {r: i for i, r in enumerate(REGIONS)}
UPPERARM_FRACTION = 0.30     # proximal share of the shoulder-to-elbow bone labelled UpperArm (the rest is Arm)
EYE_JOINTS = (23, 24)
# dominant skinning joint -> region (joints 16/17 are split along the bone, hand joints are handled by range)
_JOINT_REGION = {0: "Hips", 3: "Torso", 6: "Torso", 9: "Torso", 12: "Head", 15: "Head", 22: "Head", 23: "Head",
                 24: "Head", 13: "L_Shoulder", 14: "R_Shoulder", 18: "L_ForeArm", 19: "R_ForeArm", 20: "L_Hand",
                 21: "R_Hand", 1: "L_UpLeg", 2: "R_UpLeg", 4: "L_Leg", 5: "R_Leg", 7: "L_Foot", 8: "R_Foot",
                 10: "L_Foot", 11: "R_Foot"}

R_CANON = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])   # to_canon as a matrix (det = +1)


def to_canon(x: np.ndarray) -> np.ndarray:
    """SMPL-X y-up -> canonical z-up, (x, y, z) -> (x, -z, y). Works for points and directions."""
    y = x[..., [0, 2, 1]].copy()
    y[..., 1] *= -1
    return y


def rodrigues(aa: torch.Tensor) -> torch.Tensor:
    """Axis-angle (..., 3) -> rotation matrices (..., 3, 3)."""
    th = aa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = aa / th
    K = torch.zeros(aa.shape[:-1] + (3, 3), dtype=aa.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    R = torch.eye(3, dtype=aa.dtype) + s * K + (1 - c) * K @ K
    small = (aa.norm(dim=-1) < 1e-8)[..., None, None]
    return torch.where(small, torch.eye(3, dtype=aa.dtype).expand_as(R), R)


def source_frames(start: int, n: int, n_src: int):
    """For output frames start..start+n-1: neighbouring source indices (i0, i1) and interpolation weights."""
    t = (start + np.arange(n)) * DT * SOURCE_HZ
    i0 = np.clip(np.floor(t).astype(np.int64), 0, n_src - 1)
    i1 = np.clip(i0 + 1, 0, n_src - 1)
    w = np.clip(t - i0, 0.0, 1.0)
    w[i0 == i1] = 0.0
    return i0, i1, w


class SMPLXBody:
    """SMPL-X model file (``SMPLX_NEUTRAL.npz`` from https://smpl-x.is.tue.mpg.de, not redistributed here)."""

    def __init__(self, path: str | Path):
        path = Path(path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"SMPL-X model not found: {path}. Download SMPLX_NEUTRAL.npz from "
                                    "https://smpl-x.is.tue.mpg.de (registration required).")
        m = np.load(path, allow_pickle=True)
        self.v_template = torch.tensor(m["v_template"], dtype=torch.float64)
        self.shapedirs = torch.tensor(m["shapedirs"][:, :, :10], dtype=torch.float64)
        self.posedirs = torch.tensor(np.asarray(m["posedirs"]).reshape(-1, 486).T, dtype=torch.float32)  # (486, 3V)
        self.J_regressor = torch.tensor(m["J_regressor"], dtype=torch.float64)
        self.weights = torch.tensor(m["weights"], dtype=torch.float32)
        self.parents = m["kintree_table"][0].astype(np.int64)
        self.parents[0] = -1
        self.faces = m["f"].astype(np.int64)
        self.nv = len(m["v_template"])
        dominant = m["weights"].argmax(1)
        self.vertex_region = self._regions(dominant, m["v_template"])
        self.eye_vertex = np.isin(dominant, EYE_JOINTS)
        self.face_ok = ~self.eye_vertex[self.faces].any(1)        # faces touching an eyeball are not body exterior

    def _regions(self, dominant, vt):
        J0 = self.J_regressor.numpy() @ vt
        reg = np.full(len(dominant), -1, np.int64)
        for j, r in _JOINT_REGION.items():
            reg[dominant == j] = REGION_ID[r]
        reg[(dominant >= 25) & (dominant <= 39)] = REGION_ID["L_Hand"]
        reg[(dominant >= 40) & (dominant <= 54)] = REGION_ID["R_Hand"]
        for side, shoulder, elbow in (("L", 16, 18), ("R", 17, 19)):
            idx = np.where(dominant == shoulder)[0]
            a, b = J0[shoulder], J0[elbow]
            frac = ((vt[idx] - a) @ (b - a)) / np.dot(b - a, b - a)
            reg[idx] = np.where(frac < UPPERARM_FRACTION, REGION_ID[side + "_UpperArm"], REGION_ID[side + "_Arm"])
        assert (reg >= 0).all()
        return reg

    def shaped(self, betas):
        """Rest vertices and joints for the given shape (y-up)."""
        b = torch.as_tensor(np.asarray(betas, np.float64).reshape(1, 10))
        vs = self.v_template + torch.einsum("vck,bk->vc", self.shapedirs, b)
        return vs, self.J_regressor @ vs

    def canonical(self, betas):
        """Zero-pose vertices in canonical z-up metres, and the mesh height."""
        vs, _ = self.shaped(betas)
        v = to_canon(vs.numpy())
        return v, float(v[:, 2].max() - v[:, 2].min())

    def lbs(self, betas, root, body, lhand, rhand, trans, chunk=64):
        """Posed vertices (T, V, 3) and joints (T, 55, 3), float32, SMPL-X frame (y-up)."""
        vs, J = self.shaped(betas)
        vs32, J32 = vs.float(), J.float()
        T = len(root)
        out = np.empty((T, self.nv, 3), np.float32)
        jout = np.empty((T, 55, 3), np.float32)
        eye = torch.eye(3)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            n = e - s
            aa = torch.zeros(n, 55, 3)
            aa[:, 0] = torch.as_tensor(root[s:e], dtype=torch.float32)
            aa[:, 1:22] = torch.as_tensor(body[s:e], dtype=torch.float32).reshape(n, 21, 3)
            aa[:, 25:40] = torch.as_tensor(lhand[s:e], dtype=torch.float32).reshape(n, 15, 3)
            aa[:, 40:55] = torch.as_tensor(rhand[s:e], dtype=torch.float32).reshape(n, 15, 3)
            R = rodrigues(aa.double()).float()                               # (n, 55, 3, 3)
            pose_feature = (R[:, 1:] - eye).reshape(n, 486)
            vp = vs32[None] + (pose_feature @ self.posedirs).reshape(n, self.nv, 3)
            G = torch.zeros(n, 55, 4, 4)
            for j in range(55):
                Tl = torch.eye(4).repeat(n, 1, 1)
                Tl[:, :3, :3] = R[:, j]
                p = self.parents[j]
                Tl[:, :3, 3] = J32[j] - (J32[p] if p >= 0 else 0)
                G[:, j] = Tl if p < 0 else G[:, p] @ Tl
            jpos = G[:, :, :3, 3].clone()
            A = G.clone()
            A[:, :, :3, 3] -= torch.einsum("tjab,jb->tja", G[:, :, :3, :3], J32)
            Tv = torch.einsum("vj,tjab->tvab", self.weights, A)
            v = torch.einsum("tvab,tvb->tva", Tv[..., :3, :3], vp) + Tv[..., :3, 3]
            tr = torch.as_tensor(trans[s:e], dtype=torch.float32)[:, None]
            out[s:e] = (v + tr).numpy()
            jout[s:e] = (jpos + tr).numpy()
        return out, jout

    def posed_window(self, actor: dict, start: int, n: int):
        """Canonical z-up posed vertices (n, V, 3) and joints (n, 55, 3) for 50 Hz frames start..start+n-1."""
        i0, i1, w = source_frames(start, n, len(actor["trans"]))
        need = np.unique(np.concatenate([i0, i1]))
        v, j = self.lbs(actor["betas"], actor["root_orient"][need], actor["pose_body"][need],
                        actor["pose_lhand"][need], actor["pose_rhand"][need], actor["trans"][need])
        pos = {k: i for i, k in enumerate(need)}
        a, b = np.array([pos[k] for k in i0]), np.array([pos[k] for k in i1])
        ww = w[:, None, None].astype(np.float32)
        V = v[a] * (1 - ww) + v[b] * ww
        Jt = j[a] * (1 - ww) + j[b] * ww
        return to_canon(V), to_canon(Jt)

    def floor_height(self, actors, stride: int = 4) -> float:
        """2nd percentile over the whole recording of the per-frame lowest foot vertex, over both people."""
        foot = np.isin(self.vertex_region, [REGION_ID["L_Foot"], REGION_ID["R_Foot"]])
        lows = []
        for a in actors:
            idx = np.arange(0, len(a["trans"]), stride)
            v, _ = self.lbs(a["betas"], a["root_orient"][idx], a["pose_body"][idx], a["pose_lhand"][idx],
                            a["pose_rhand"][idx], a["trans"][idx])
            lows.append(to_canon(v[:, foot])[..., 2].min(1))
        return float(np.percentile(np.concatenate(lows), 2))


def standardize(x, scale: float, floor: float) -> np.ndarray:
    """Move the floor to z = 0, then scale about the origin."""
    y = np.array(x, dtype=np.float64, copy=True)
    y[..., 2] -= floor
    return y * scale
