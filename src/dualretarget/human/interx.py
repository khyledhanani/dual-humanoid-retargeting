"""Inter-X two-person recordings (https://github.com/liangxuy/Inter-X).

The dataset is not redistributed. After download, a recording ``G001T000A000R000`` is expected at

    <root>/motions/G001T000A000R000/P1.npz, P2.npz      SMPL-X parameters, 120 Hz (needed by both methods)
    <root>/skeletons/G001T000A000R000/P1.npy, P2.npy    64-joint OptiTrack skeletons, y-up metres, 120 Hz
                                                         (needed by Rhythm and for measured finger poses)
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .smplx import DT, SOURCE_HZ

RECORDING_ID = re.compile(r"G\d{3}T\d{3}A\d{3}R\d{3}")
SMPLX_KEYS = ("root_orient", "pose_body", "pose_lhand", "pose_rhand", "trans", "betas")

# Inter-X's official OptiTrack -> SMPL-X body joint selection: 21 named joints of the 64-joint skeleton.
SKELETON_JOINTS = {
    "pelvis": 0, "left_hip": 6, "right_hip": 1, "spine1": 11, "left_knee": 7, "right_knee": 2, "left_ankle": 8,
    "right_ankle": 3, "spine3": 12, "left_foot": 9, "right_foot": 4, "neck": 61, "left_collar": 37,
    "right_collar": 13, "head": 62, "left_shoulder": 38, "right_shoulder": 14, "left_elbow": 39, "right_elbow": 15,
    "left_wrist": 40, "right_wrist": 16,
}
# Finger chains of the 64-joint skeleton: wrist and (MCP, PIP, DIP, tip) per finger.
HAND_CHAINS = {
    "L": (40, {"pinky": (41, 42, 43, 44), "ring": (45, 46, 47, 48), "middle": (49, 50, 51, 52),
               "index": (53, 54, 55, 56), "thumb": (57, 58, 59, 60)}),
    "R": (16, {"pinky": (17, 18, 19, 20), "ring": (21, 22, 23, 24), "middle": (25, 26, 27, 28),
               "index": (29, 30, 31, 32), "thumb": (33, 34, 35, 36)}),
}


def to_zup(xyz: np.ndarray) -> np.ndarray:
    """Inter-X world (y-up) -> canonical z-up, (x, y, z) -> (x, -z, y)."""
    out = np.asarray(xyz)[..., [0, 2, 1]].copy()
    out[..., 1] *= -1
    return out


def frame_count(n_source: int, source_dt: float = 1 / SOURCE_HZ, dt: float = DT) -> int:
    """Number of frames at t = 0, dt, 2 dt, ... that ``n_source`` samples cover, an end exactly on a frame included.

    Every count goes through here: the quotient of such an end can round to just below the whole number.
    """
    return int(np.floor((n_source - 1) * source_dt / dt + 1e-6)) + 1


def resample(values: np.ndarray, source_dt: float, dt: float = DT) -> np.ndarray:
    """Linear interpolation along axis 0 onto t = 0, dt, 2 dt, ... (float32 output)."""
    time = np.arange(len(values)) * source_dt
    target = np.arange(frame_count(len(values), source_dt, dt)) * dt
    flat = np.asarray(values).reshape(len(values), -1)
    return np.stack([np.interp(target, time, x) for x in flat.T], axis=-1).reshape(
        (len(target),) + values.shape[1:]).astype(np.float32)


@dataclass(frozen=True)
class InterXPair:
    """One recording of two people: SMPL-X parameters and, optionally, the captured skeletons."""

    recording_id: str
    smplx: tuple[dict, dict]                               # per person, Inter-X ``motions`` arrays
    skeleton: tuple[np.ndarray, np.ndarray] | None = None  # per person (T, 64, 3), Inter-X ``skeletons``

    @classmethod
    def load(cls, root: str | Path, recording_id: str, skeleton: bool = True) -> InterXPair:
        if not RECORDING_ID.fullmatch(recording_id):
            raise ValueError(f"not an Inter-X recording id: {recording_id!r}")
        root = Path(root).expanduser()
        people = []
        for p in ("P1", "P2"):
            path = root / "motions" / recording_id / f"{p}.npz"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found (expected <root>/motions/<id>/P1.npz, P2.npz)")
            with np.load(path, allow_pickle=False) as f:
                people.append({k: f[k] for k in f.files})
        skel = None
        if skeleton:
            paths = [root / "skeletons" / recording_id / f"{p}.npy" for p in ("P1", "P2")]
            if all(p.exists() for p in paths):
                skel = tuple(np.load(p) for p in paths)
        return cls(recording_id, tuple(people), skel)

    @property
    def n_source_frames(self) -> int:
        return len(self.smplx[0]["trans"])

    @property
    def n_frames(self) -> int:
        """Number of 50 Hz frames the recording covers."""
        n = self.n_source_frames
        if self.skeleton is not None:
            n = min(n, len(self.skeleton[0]), len(self.skeleton[1]))
        return frame_count(n)

    def require_skeleton(self) -> tuple[np.ndarray, np.ndarray]:
        if self.skeleton is None:
            raise ValueError(f"{self.recording_id}: skeletons/<id>/P1.npy and P2.npy are needed for this step")
        return self.skeleton

    def body_joints(self) -> tuple[np.ndarray, list[str]]:
        """(T, 2, 21, 3) z-up float32 body joints at 120 Hz and their names."""
        p1, p2 = self.require_skeleton()
        idx = list(SKELETON_JOINTS.values())
        xyz = to_zup(np.stack([p1[:, idx], p2[:, idx]], axis=1))
        return xyz.astype(np.float32), list(SKELETON_JOINTS)

    def body_joints_50hz(self) -> tuple[np.ndarray, list[str]]:
        xyz, names = self.body_joints()
        return resample(xyz, 1 / SOURCE_HZ), names

    def hand_skeleton_50hz(self) -> np.ndarray:
        """(T, 2, 64, 3) z-up full skeletons at 50 Hz (fingers included)."""
        p1, p2 = self.require_skeleton()
        return np.stack([resample(to_zup(p), 1 / SOURCE_HZ) for p in (p1, p2)], 1)


def inspire_actuation(skeleton: np.ndarray) -> np.ndarray:
    """Map one person's (T, 64, 3) skeleton to (T, 12) Inspire RH56 actuated angles.

    Order: [L_thumb_yaw, L_thumb_pitch, L_index, L_middle, L_ring, L_pinky, then the same for R]. Finger curl is a
    weighted sum of the MCP, PIP and DIP bend angles; thumb opposition is the thumb ray's alignment with the palm
    normal.
    The mapping is geometric (no learned or per-action terms) and invariant to the skeleton's world frame.
    """
    if skeleton.ndim != 3 or skeleton.shape[1:] != (64, 3):
        raise ValueError(f"expected (T, 64, 3), got {skeleton.shape}")
    out = np.zeros((len(skeleton), 12), dtype=np.float32)
    for side_idx, side in enumerate(("L", "R")):
        wrist_id, chains = HAND_CHAINS[side]
        w = skeleton[:, wrist_id]
        palm_fwd = _unit(skeleton[:, chains["middle"][0]] - w)
        palm_across = _unit(skeleton[:, chains["index"][0]] - skeleton[:, chains["pinky"][0]])
        palm_norm = _unit(np.cross(palm_across, palm_fwd))        # out of the palm for the right hand
        if side == "L":
            palm_norm = -palm_norm
        for fi, finger in enumerate(("index", "middle", "ring", "pinky")):
            j0, j1, j2, j3 = chains[finger]
            metacarpal = skeleton[:, j0] - w
            proximal = skeleton[:, j1] - skeleton[:, j0]
            middle = skeleton[:, j2] - skeleton[:, j1]
            distal = skeleton[:, j3] - skeleton[:, j2]
            curl = 0.55 * _bend(metacarpal, proximal) + 0.45 * _bend(proximal, middle) + 0.25 * _bend(middle, distal)
            out[:, side_idx * 6 + 2 + fi] = np.clip(curl, 0.0, 1.65)
        t0, t1, t2, t3 = chains["thumb"]
        ray = _unit(skeleton[:, t2] - skeleton[:, t0])
        opposition = np.einsum("...i,...i->...", ray, palm_norm)
        out[:, side_idx * 6 + 0] = np.clip(0.35 + 1.15 * np.maximum(opposition, -0.35), -0.05, 1.25)
        flex = 0.35 * _bend(skeleton[:, t1] - skeleton[:, t0], skeleton[:, t2] - skeleton[:, t1]) \
            + 0.35 * _bend(skeleton[:, t2] - skeleton[:, t1], skeleton[:, t3] - skeleton[:, t2])
        out[:, side_idx * 6 + 1] = np.clip(flex, -0.05, 0.55)
    return out


def measured_hands_50hz(pair: InterXPair) -> np.ndarray:
    """(T, 2, 12) Inspire actuation of both people from their captured fingers, at 50 Hz."""
    p1, p2 = pair.require_skeleton()
    return np.stack([resample(inspire_actuation(p), 1 / SOURCE_HZ) for p in (p1, p2)], 1)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def _bend(u, v):
    c = np.clip(np.einsum("...i,...i->...", _unit(u), _unit(v)), -1.0, 1.0)
    return np.arccos(c)
