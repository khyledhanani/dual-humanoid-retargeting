"""Per-recording Rhythm targets from the captured Inter-X skeletons (and SMPL-X parameters for link orientations).

P_ind^k = s_k P_raw^k scales each person to the robot (s_k = robot pelvis height / person's standing pelvis height);
P_uni^k = s_uni P_raw^k with s_uni = (s_1 + s_2) / 2 gives the inter-person targets. The floor is moved to z = 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from ..human.interx import InterXPair
from ..human.smplx import rodrigues, source_frames
from ..robot.model import PELVIS_HEIGHT
from .config import RhythmConfig
from .keypoints import BODY_KEYPOINTS, FOOT_KEYPOINTS, HAND_KEYPOINTS, N_KEYPOINTS

# Links whose orientation is tracked: (G1 link, SMPL-X joint, SMPL-X kinematic chain from the root to that joint)
ROTATION_LINKS = (("pelvis", 0, (0,)), ("torso_link", 9, (0, 3, 6, 9)),
                  ("left_ankle_roll_link", 7, (0, 1, 4, 7)), ("right_ankle_roll_link", 8, (0, 2, 5, 8)))
# columns: the G1 link's x (forward), y (left), z (up) axes in SMPL-X joint axes (x left, y up, z forward)
M_G1 = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
C_CANON = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])     # SMPL-X y-up -> canonical z-up
MIN_STANDING_PELVIS = 0.4                                            # m, guards the scale against crouched recordings


@dataclass
class RhythmSource:
    p_ind: np.ndarray        # (T, 2, 21, 3) keypoints scaled per person, floor at z = 0
    p_uni: np.ndarray        # (T, 2, 21, 3) keypoints at the common scale
    rot: np.ndarray          # (T, 2, 4, 3, 3) source orientations of ROTATION_LINKS as G1 link frames
    support: np.ndarray      # (T, 2, 2) strict foot contact
    scale: np.ndarray        # (2,) per-person scale s_k
    scale_uni: float         # s_uni
    floor: float             # source floor height (m, unscaled)
    root_init: np.ndarray    # (2, 3)
    yaw_init: np.ndarray     # (2,)

    def __len__(self) -> int:
        return len(self.p_ind)


def link_rotations(act: dict, start: int, n: int) -> np.ndarray:
    """(n, 4, 3, 3) world orientations of ROTATION_LINKS at 50 Hz, as G1 link frames in the canonical z-up frame.

    Between source frames the rotation is interpolated along the geodesic.
    """
    i0, i1, w = source_frames(start, n, len(act["trans"]))
    need = np.unique(np.r_[i0, i1])
    body = np.asarray(act["pose_body"])[need].reshape(len(need), 21, 3)
    aa = np.concatenate([act["root_orient"][need][:, None], body], 1)
    Rl = rodrigues(torch.as_tensor(aa, dtype=torch.float64)).numpy()
    pos = {k: i for i, k in enumerate(need)}
    a, b = np.array([pos[k] for k in i0]), np.array([pos[k] for k in i1])
    out = np.empty((n, len(ROTATION_LINKS), 3, 3))
    for li, (_, _, chain) in enumerate(ROTATION_LINKS):
        G = np.broadcast_to(np.eye(3), (len(need), 3, 3)).copy()
        for c in chain:
            G = G @ Rl[:, c]
        W = C_CANON @ G @ M_G1
        R0, R1 = W[a], W[b]
        d = Rotation.from_matrix(np.einsum("kba,kbc->kac", R0, R1)).as_rotvec()
        out[:, li] = R0 @ Rotation.from_rotvec(d * w[:, None]).as_matrix()
    return out


def prepare_source(pair: InterXPair, n_frames: int, config: RhythmConfig | None = None,
                   start: int = 0) -> RhythmSource:
    """Rhythm targets for 50 Hz frames start .. start + n_frames - 1."""
    config = config or RhythmConfig()
    n = n_frames
    xyz, names = pair.body_joints_50hz()
    xyz = xyz[start:start + n]
    hands = pair.hand_skeleton_50hz()[start:start + n]
    if len(xyz) != n or len(hands) != n:
        raise ValueError(f"{pair.recording_id}: frames {start}..{start + n - 1} exceed the recording")
    feet = [names.index("left_ankle"), names.index("right_ankle")]
    pelvis = names.index("pelvis")
    floor = float(np.percentile(xyz[:, :, feet, 2], 5))
    raw = np.empty((n, 2, N_KEYPOINTS, 3))
    raw[:, :, :len(BODY_KEYPOINTS)] = xyz[:, :, [names.index(k[3]) for k in BODY_KEYPOINTS]]
    for extra, (_, _, points) in enumerate(HAND_KEYPOINTS):
        pt = hands[:, :, points[0]].copy()
        if len(points) == 2:
            pt = 0.5 * (pt + hands[:, :, points[1]])
        raw[:, :, len(BODY_KEYPOINTS) + extra] = pt
    raw[..., 2] -= floor
    standing = np.percentile(xyz[:, :, pelvis, 2] - floor, 90, axis=0)          # per person
    s = PELVIS_HEIGHT / np.maximum(standing, MIN_STANDING_PELVIS)
    s_uni = float(s.mean())
    p_ind = raw * s[None, :, None, None]
    p_uni = raw * s_uni
    rot = np.stack([link_rotations(act, start, n) for act in pair.smplx], 1)
    P = p_ind[:, :, FOOT_KEYPOINTS]
    zmin = P[..., 2].min(axis=(0, 2))
    speed = np.linalg.norm(np.gradient(P, config.dt, axis=0), axis=-1)
    support = (P[..., 2] - zmin[None, :, None] < config.support_height) & (speed < config.support_speed)
    root_init = np.stack([np.r_[p_uni[0, k, 0, :2], PELVIS_HEIGHT] for k in (0, 1)])
    yaw_init = np.array([np.arctan2(rot[0, k, 0][1, 0], rot[0, k, 0][0, 0]) for k in (0, 1)])
    return RhythmSource(p_ind, p_uni, rot, support, s, s_uni, floor, root_init, yaw_init)
