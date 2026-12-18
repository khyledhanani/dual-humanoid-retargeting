"""Interaction metrics of OmniInteract (App. C.3) on the 4,096 corresponded surface slots of each person and robot.

* CIE, contact interface error: over source slot pairs (person 1, person 2) closer than tau_c = 2 cm, the mean of
  |(x1_i - x2_j) - (h1_i - h2_j)|, in % of the body scale s_body = 1.32 m (``S_BODY``).
* NGE, near-field geometry error: the same deviation over pairs within tau_n = 15 cm that are not contact pairs (and
  whose endpoints are not both contact endpoints). Evaluated on every second frame (``NGE_STRIDE``, our
  choice to bound cost; the paper describes no subsampling).
* C-F1: F1 of the set of (region, region) pairs in contact (< tau_c) on the robots against the source, pooled.
* MPD: deepest robot A-B penetration.

The source is the standardised SMPL-X motion with the people's measured fingers, at the scale the method used.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .human.interx import InterXPair
from .human.smplx import SMPLXBody
from .result import RetargetResult
from .robot.model import DualG1
from .scar.correspondence import RobotSlots, SurfaceCorrespondence
from .scar.source import slots_from_vertices

S_BODY = 1.32                 # m, normaliser of CIE and NGE (App. C.3, "canonical humanoid body scale")
TAU_C, TAU_N = 0.02, 0.15     # m, contact and near-field thresholds (App. C.3)
NGE_STRIDE = 2                # inferred: NGE on every second frame


def robot_surface(result: RetargetResult, robot: DualG1, slots: RobotSlots) -> np.ndarray:
    """(T, 2, N, 3) robot surface slots of a result, rebuilt from its per-robot arrays."""
    out = []
    for t in range(len(result)):
        for r in (0, 1):
            robot.data.qpos[robot.hand_q[r]] = robot.hands.expand(result.hands[t, r])
        robot.set_state(result.root_pos[t, 0], result.root_quat_xyzw[t, 0], result.joints[t, 0],
                        result.root_pos[t, 1], result.root_quat_xyzw[t, 1], result.joints[t, 1])
        out.append(np.stack([slots.world(a)[0] for a in (0, 1)]))
    return np.stack(out)


def source_surface(body: SMPLXBody, corr: SurfaceCorrespondence, pair: InterXPair, start: int, n: int,
                   scale: float, neutral_hands: bool = False) -> np.ndarray:
    """(T, 2, N, 3) source surface slots (measured fingers unless ``neutral_hands``), scaled; floor not moved."""
    faces = body.faces[corr.face]
    H = np.empty((n, 2, len(corr), 3))
    for a, act in enumerate(pair.smplx):
        act = dict(act)
        if neutral_hands:
            act["pose_lhand"] = np.zeros_like(act["pose_lhand"])
            act["pose_rhand"] = np.zeros_like(act["pose_rhand"])
        V, _ = body.posed_window(act, start, n)
        H[:, a] = slots_from_vertices(V.astype(np.float64), faces, corr.bary) * scale
    return H


def contact_counts(X: np.ndarray, H: np.ndarray, region: np.ndarray, nge_stride: int = NGE_STRIDE) -> dict:
    """Sums behind CIE, NGE and C-F1 for robot slots X and source slots H, both (T, 2, N, 3)."""
    nreg = int(region.max()) + 1
    cie_sum = cie_n = nge_sum = nge_n = 0.0
    tp = fp = fn = 0
    for t in range(len(H)):
        h1, h2 = H[t, 0], H[t, 1]
        x1, x2 = X[t, 0], X[t, 1]
        far = TAU_N if t % nge_stride == 0 else TAU_C
        sm = cKDTree(h1).sparse_distance_matrix(cKDTree(h2), far, output_type="ndarray")
        i, j, dist = sm["i"], sm["j"], sm["v"]
        c = dist <= TAU_C
        if len(i):
            dev = np.linalg.norm((x1[i] - x2[j]) - (h1[i] - h2[j]), axis=1)
            cie_sum += dev[c].sum()
            cie_n += c.sum()
            if t % nge_stride == 0:
                ci, cj = np.zeros(len(h1), bool), np.zeros(len(h2), bool)
                ci[i[c]] = True
                cj[j[c]] = True
                near = (~c) & ~(ci[i] & cj[j])
                nge_sum += dev[near].sum()
                nge_n += near.sum()
        src = np.zeros((nreg, nreg), bool)
        src[region[i[c]], region[j[c]]] = True
        rm = cKDTree(x1).sparse_distance_matrix(cKDTree(x2), TAU_C, output_type="ndarray")
        rob = np.zeros((nreg, nreg), bool)
        rob[region[rm["i"]], region[rm["j"]]] = True
        tp += int((src & rob).sum())
        fp += int((~src & rob).sum())
        fn += int((src & ~rob).sum())
    return dict(cie_sum=float(cie_sum), cie_n=int(cie_n), nge_sum=float(nge_sum), nge_n=int(nge_n), tp=tp, fp=fp, fn=fn)


def evaluate(result: RetargetResult, pair: InterXPair, body: SMPLXBody, corr: SurfaceCorrespondence | None = None,
             robot: DualG1 | None = None, neutral_source_hands: bool = False) -> dict:
    """Per-recording metrics of a result, over all of its frames.

    The result's metadata must hold ``start`` (first source frame) and ``scale`` (the human-to-robot scale it used).
    """
    corr = corr or SurfaceCorrespondence.load()
    robot = robot or DualG1()
    n = len(result)
    X = robot_surface(result, robot, RobotSlots(robot, corr))
    H = source_surface(body, corr, pair, int(result.metadata.get("start", 0)), n, float(result.metadata["scale"]),
                       neutral_source_hands)
    out = dict(recording_id=pair.recording_id, method=result.method, frames=n, **contact_counts(X, H, corr.region))
    out.update(cie=_pct(out["cie_sum"], out["cie_n"]), nge=_pct(out["nge_sum"], out["nge_n"]),
               c_f1=_f1(out["tp"], out["fp"], out["fn"]), mpd_mm=1000 * result.max_penetration,
               valid_fraction=result.valid_fraction)
    return out


def summarize(per_recording: list[dict]) -> dict:
    """Aggregate as in OmniInteract: CIE and NGE averaged over recordings, C-F1 pooled over all frames."""
    cie = [r["cie"] for r in per_recording if r["cie_n"]]
    nge = [r["nge"] for r in per_recording if r["nge_n"]]
    tp, fp, fn = (sum(r[k] for r in per_recording) for k in ("tp", "fp", "fn"))
    mpd = [r["mpd_mm"] for r in per_recording]
    return dict(recordings=len(per_recording), cie=float(np.mean(cie)) if cie else None,
                nge=float(np.mean(nge)) if nge else None, c_f1=_f1(tp, fp, fn),
                mpd_mm_mean=float(np.mean(mpd)), mpd_mm_median=float(np.median(mpd)),
                valid_fraction_mean=float(np.mean([r["valid_fraction"] for r in per_recording])))


def _pct(total, count):
    return 100 * total / count / S_BODY if count else None


def _f1(tp, fp, fn):
    return 100 * 2 * tp / max(2 * tp + fp + fn, 1)
