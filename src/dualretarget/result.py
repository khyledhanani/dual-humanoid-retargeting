"""Retargeted two-robot motion and its per-frame solver diagnostics."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .robot.model import DualG1

FORMAT_VERSION = 1


@dataclass
class RetargetResult:
    """Motion of robots A and B at 50 Hz.

    Per-robot arrays have a robot axis of length 2 (A, B). ``qpos`` is the exact solver output: the full MuJoCo
    configuration of the two-robot model (``dualretarget.robot.DualG1``). The per-robot arrays are float32 copies of
    it in a model-independent layout:

    * ``root_pos`` (T, 2, 3): pelvis position, z-up metres;
    * ``root_quat_xyzw`` (T, 2, 4): pelvis orientation;
    * ``joints`` (T, 2, 29): body joint angles in ``DualG1.joint_names`` order;
    * ``hands`` (T, 2, 12): Inspire actuation, left hand then right (``InspireHands.actuated_names``).
    """

    method: str
    root_pos: np.ndarray
    root_quat_xyzw: np.ndarray
    joints: np.ndarray
    hands: np.ndarray
    qpos: np.ndarray
    min_robot_distance: np.ndarray            # (T,) signed robot A-B distance (m), capped at 0.2; < 0 is penetration
    diagnostics: dict = field(default_factory=dict)   # per-frame solver diagnostics, each (T, ...)
    metadata: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_solution(cls, method: str, robot: DualG1, qpos: np.ndarray, hand_a, hand_b,
                      diagnostics: dict, *, distances: np.ndarray | None = None) -> RetargetResult:
        Q = np.asarray(qpos)
        pq = robot.partner_q
        if distances is None:
            distances = np.empty(len(Q))
            for i, q in enumerate(Q):
                robot.forward(q)
                distances[i] = robot.min_robot_distance()
        elif distances.shape != (len(Q),):
            raise ValueError("Expected one minimum distance per pose")
        quat_xyzw = np.stack([Q[:, [4, 5, 6, 3]], Q[:, [pq + 4, pq + 5, pq + 6, pq + 3]]], 1)
        return cls(method=method,
                   root_pos=np.stack([Q[:, 0:3], Q[:, pq:pq + 3]], 1).astype(np.float32),
                   root_quat_xyzw=quat_xyzw.astype(np.float32),
                   joints=np.stack([Q[:, robot.q_ids[0]], Q[:, robot.q_ids[1]]], 1).astype(np.float32),
                   hands=np.stack([np.asarray(hand_a, np.float32), np.asarray(hand_b, np.float32)], 1),
                   qpos=Q, min_robot_distance=distances, diagnostics=dict(diagnostics),
                   metadata=dict(format_version=FORMAT_VERSION, joint_names=list(robot.joint_names),
                                 hand_actuated_names=list(robot.hands.actuated_names), fps=50))

    def __len__(self) -> int:
        return len(self.qpos)

    @property
    def valid_fraction(self) -> float:
        """Share of frames whose final state met the solver's acceptance tolerance."""
        return float(np.mean(self.diagnostics["valid"])) if "valid" in self.diagnostics else float("nan")

    @property
    def max_penetration(self) -> float:
        """Deepest robot A-B penetration over the motion (m, >= 0)."""
        return float(max(0.0, -self.min_robot_distance.min()))

    def frames(self, start: int, stop: int | None = None) -> RetargetResult:
        """Copy restricted to frames start .. stop - 1."""
        sl = slice(start, stop)
        meta = dict(self.metadata)
        meta["start"] = int(meta.get("start", 0)) + start
        return RetargetResult(self.method, self.root_pos[sl], self.root_quat_xyzw[sl], self.joints[sl],
                              self.hands[sl], self.qpos[sl], self.min_robot_distance[sl],
                              {k: v[sl] for k, v in self.diagnostics.items()}, meta)

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = dict(root_pos=self.root_pos, root_quat_xyzw=self.root_quat_xyzw, joints=self.joints, hands=self.hands,
                      qpos=self.qpos, min_robot_distance=self.min_robot_distance)
        arrays.update({f"diag_{k}": np.asarray(v) for k, v in self.diagnostics.items()})
        meta = dict(self.metadata, method=self.method)
        np.savez_compressed(path, metadata=np.array(json.dumps(meta, default=_json_default)), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> RetargetResult:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["metadata"]))
            diag = {k[len("diag_"):]: z[k] for k in z.files if k.startswith("diag_")}
            return cls(method=meta.pop("method"), root_pos=z["root_pos"], root_quat_xyzw=z["root_quat_xyzw"],
                       joints=z["joints"], hands=z["hands"], qpos=z["qpos"], min_robot_distance=z["min_robot_distance"],
                       diagnostics=diag, metadata=meta)


def _json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serialisable: {type(x)}")
