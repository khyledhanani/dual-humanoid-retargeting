"""Human-robot surface correspondence and the robot side of it: 4,096 surface slots per actor.

Each slot is a point on the SMPL-X surface (a triangle and barycentric coordinates) paired with a point on the G1's
exterior collision surface, rigidly bound to one robot link (OmniInteract Eq. 9: x(q) = R_b(q) x_local + t_b(q)).
The packaged table was built by ``dualretarget build-correspondence`` (see ``build_correspondence.py``) and contains
only indices into the SMPL-X topology, region labels and robot-side geometry.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..robot.model import PARTNER, DualG1

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "g1_inspire_smplx_correspondence.npz"
RUNTIME_KEYS = ("face", "bary", "region", "body_name", "local_pos", "local_normal", "robot_normal_world", "neighbors",
                "pose_set_1", "pose_set_2", "foot_L", "foot_R", "h_robot")


@dataclass(frozen=True)
class SurfaceCorrespondence:
    face: np.ndarray                 # (N,) SMPL-X face of each slot
    bary: np.ndarray                 # (N, 3) barycentric coordinates in that face
    region: np.ndarray               # (N,) body region id (dualretarget.human.smplx.REGIONS)
    body_name: np.ndarray            # (N,) robot link carrying the slot
    local_pos: np.ndarray            # (N, 3) slot position in the link frame
    local_normal: np.ndarray         # (N, 3) outward surface normal in the link frame
    robot_normal_world: np.ndarray   # (N, 3) normal in the robot's canonical T-pose (world frame)
    neighbors: np.ndarray            # (N, K) geodesic neighbours on the human template, -1 padded
    pose_sets: tuple[np.ndarray, np.ndarray]   # slots used by the pose term, per actor
    foot_slots: tuple[np.ndarray, np.ndarray]  # sole slots of the left and right foot
    h_robot: float                   # robot height in the canonical pose (m)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> SurfaceCorrespondence:
        with np.load(path, allow_pickle=False) as z:
            f = {k: z[k] for k in RUNTIME_KEYS}
        return cls(face=f["face"], bary=f["bary"], region=f["region"], body_name=f["body_name"],
                   local_pos=f["local_pos"].astype(np.float64), local_normal=f["local_normal"].astype(np.float64),
                   robot_normal_world=f["robot_normal_world"], neighbors=f["neighbors"],
                   pose_sets=(f["pose_set_1"], f["pose_set_2"]), foot_slots=(f["foot_L"], f["foot_R"]),
                   h_robot=float(f["h_robot"]))

    def __len__(self) -> int:
        return len(self.face)


def skew(v: np.ndarray) -> np.ndarray:
    """(..., 3) -> (..., 3, 3) cross-product matrices."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


class RobotSlots:
    """World positions, normals and their Jacobians of both robots' surface slots at the current model state."""

    def __init__(self, robot: DualG1, corr: SurfaceCorrespondence):
        import mujoco
        self._mujoco = mujoco
        self.robot, self.corr = robot, corr
        m = robot.model
        names = [str(x) for x in corr.body_name]
        self.body = [np.array([m.body(n).id for n in names]), np.array([m.body(PARTNER + n).id for n in names])]
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))

    def world(self, r: int, idx: np.ndarray | None = None):
        """(positions, normals) in world coordinates of robot r's slots (all, or the given indices)."""
        d = self.robot.data
        b = self.body[r] if idx is None else self.body[r][idx]
        lp = self.corr.local_pos if idx is None else self.corr.local_pos[idx]
        ln = self.corr.local_normal if idx is None else self.corr.local_normal[idx]
        R = d.xmat[b].reshape(-1, 3, 3)
        return np.einsum("kab,kb->ka", R, lp) + d.xpos[b], np.einsum("kab,kb->ka", R, ln)

    def body_jacobians(self, bodies):
        """Translational and rotational Jacobians of the given bodies, as (nbody, 3, 70) tables indexed by body id.

        Only the rows of the requested bodies are filled.
        """
        m, d, active = self.robot.model, self.robot.data, self.robot.active
        Jp, Jr = np.zeros((m.nbody, 3, len(active))), np.zeros((m.nbody, 3, len(active)))
        for b in np.unique(bodies):
            self._mujoco.mj_jacBody(m, d, self._jacp, self._jacr, int(b))
            Jp[b] = self._jacp[:, active]
            Jr[b] = self._jacr[:, active]
        return Jp, Jr

    def point_jacobians(self, r, idx, X, Jp, Jr):
        """(k, 3, 70) Jacobians of slot points X (k, 3): J = Jp - [x - p_b]x Jr."""
        b = self.body[r][idx]
        return Jp[b] - skew(X - self.robot.data.xpos[b]) @ Jr[b]

    def normal_jacobians(self, r, idx, N, Jr):
        """(k, 3, 70) Jacobians of slot normals N (k, 3): dn = w x n = -[n]x w."""
        return -skew(N) @ Jr[self.body[r][idx]]
