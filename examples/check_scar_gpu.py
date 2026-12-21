"""Replay saved Inter-X windows with CPU MuJoCo and compare the two SCAR trajectories.

Run after examples/benchmark.py scar --solve-only for CPU and CUDA. This check does
not need SMPL-X files or a GPU. Contact F1 is scored separately by benchmark.py.
Use --recordings instead of --cpu for a constraint replay of distinct fixed-length prefixes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dualretarget import SCAR, RetargetResult

WINDOWS = Path(__file__).resolve().parents[1] / "benchmarks" / "interx_contact24.json"


def load(directory, window):
    rid = window["recording_id"]
    path = directory / f"{rid}.npz"
    out = RetargetResult.load(path)
    if (out.method != "scar" or out.metadata["recording_id"] != rid or out.metadata["start"] != 0
            or len(out) != window["start"] + window["frames"]):
        raise ValueError(f"Unexpected trajectory or frame range in {path}")
    if not np.isfinite(out.qpos).all():
        raise ValueError(f"Non-finite pose in {path}")
    return out


def replay(reference, cuda, start):
    q = cuda.qpos
    excess = np.array([reference.violation(q[i], q[i - 1] if i else None) for i in range(start, len(q))])
    # worst_excess returns -inf for the empty constraint set. This can occur
    # on frame zero, before speed constraints apply. NaN and +inf still fail.
    invalid = ~(excess <= reference.config.acceptance_tol)
    return excess, invalid


def check_prefixes(reference, directory, ids, frames):
    """Check all prefix frames, including invalid starts, without reoptimizing."""
    invalid_count = reported_count = false_accept = false_reject = 0
    for rid in ids:
        saved = load(directory, dict(recording_id=rid, start=0, frames=frames))
        _, invalid = replay(reference, saved, 0)
        flagged = ~saved.diagnostics["valid"]
        invalid_count += int(invalid.sum())
        reported_count += int(flagged.sum())
        false_accept += int((invalid & ~flagged).sum())
        false_reject += int((~invalid & flagged).sum())
        if invalid.any() or flagged.any():
            print(json.dumps(dict(recording_id=rid, cpu_replay_invalid=int(invalid.sum()),
                                  reported_invalid=int(flagged.sum()),
                                  disagreements=np.flatnonzero(invalid != flagged).tolist())), flush=True)
    print(json.dumps(dict(frames=frames * len(ids), cpu_replay_invalid=invalid_count,
                          reported_invalid=reported_count, false_accept=false_accept, false_reject=false_reject)))
    if false_accept or false_reject:
        raise SystemExit(1)


def compare(reference, cpu, cuda, start):
    """Keep the preceding unscored pose for the first speed check."""
    q = cuda.qpos
    delta = np.stack([reference.robot.tangent_diff(a, b)
                      for a, b in zip(cpu.qpos[start:], q[start:], strict=True)]).reshape(-1, 2, 35)
    excess, invalid = replay(reference, cuda, start)
    was_valid = cpu.diagnostics["valid"][start:]
    reported = cuda.diagnostics["valid"][start:]
    joints, root = delta[..., 6:], delta[..., :3] * 1000
    return dict(
        recording_id=cuda.metadata["recording_id"],
        frames=len(excess),
        cpu_replay_invalid=int(invalid.sum()),
        new_invalid=int(((invalid | ~reported) & was_valid).sum()),
        validity_disagreements=int((reported != ~invalid).sum()),
        max_excess=float(excess.max()),
        joint_rms_rad=float(np.sqrt(np.mean(joints**2))),
        root_component_rms_mm=float(np.sqrt(np.mean(root**2))),
        root_rotation_rms_rad=float(np.sqrt(np.mean(delta[..., 3:6]**2))),
        max_joint_rad=float(np.abs(joints).max()),
        max_root_norm_mm=float(np.linalg.norm(root, axis=-1).max()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu", type=Path, help="reference results for the 24 mixed-length windows")
    mode.add_argument("--recordings", type=Path, help="one ID per line for a fixed-length constraint replay")
    parser.add_argument("--frames", type=int, help="prefix length with --recordings (default 252)")
    parser.add_argument("--cuda", type=Path, required=True)
    args = parser.parse_args()
    if args.recordings:
        ids = args.recordings.read_text().split()
        frames = 252 if args.frames is None else args.frames
        if not ids or len(ids) != len(set(ids)) or frames < 1:
            parser.error("supply distinct recording IDs and a positive prefix length")
        check_prefixes(SCAR(), args.cuda, ids, frames)
        return
    if args.frames is not None:
        parser.error("--frames requires --recordings")
    if args.cpu.resolve() == args.cuda.resolve():
        parser.error("Use separate CPU and CUDA result directories")
    reference = SCAR()
    rows = []
    for w in json.loads(WINDOWS.read_text())["windows"]:
        row = compare(reference, load(args.cpu, w), load(args.cuda, w), w["start"])
        rows.append(row)
        print(json.dumps(row), flush=True)
    failures = [r["recording_id"] for r in rows if r["new_invalid"] or r["validity_disagreements"]
                or r["joint_rms_rad"] > 0.005 or r["root_component_rms_mm"] > 0.30]
    print(json.dumps(dict(frames=sum(r["frames"] for r in rows),
                          cpu_replay_invalid=sum(r["cpu_replay_invalid"] for r in rows),
                          failed_windows=failures)))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
