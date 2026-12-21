"""Time distinct Inter-X prefixes from raw input to saved CUDA SCAR trajectories.

The optional reference check compares all saved fields after stopping the timer.
The frame and recording counts refer to independent solves, with no padding on disk.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dualretarget import SCAR, InterXPair

PREFIXES = Path(__file__).resolve().parents[1] / "benchmarks" / "interx_prefix256.txt"


def check_outputs(out, reference, recordings):
    """Refuse to hide differences by pooling frames or averaging errors."""
    changed = {}
    fields = 0
    for rid in recordings:
        with np.load(out / f"{rid}.npz") as a, np.load(reference / f"{rid}.npz") as b:
            fields += len(a.files)
            if set(a.files) != set(b.files):
                changed[rid] = ["field names"]
                continue
            for name in a.files:
                left, right = a[name], b[name]
                if left.dtype != right.dtype or not np.array_equal(left, right):
                    changed.setdefault(rid, []).append(name)
    print(json.dumps(dict(fields=fields, changed=changed)))
    if changed:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reference", type=Path, help="optional folder of previously saved trajectories")
    ap.add_argument("--recordings", type=Path, default=PREFIXES, help="one unique Inter-X recording ID per line")
    ap.add_argument("--frames", type=int, default=252)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()
    ids = args.recordings.read_text().split()
    if not ids or len(set(ids)) != len(ids):
        ap.error("supply a nonempty list of distinct recordings")
    if min(args.frames, args.batch_size) < 1:
        ap.error("frames and batch size must be positive")
    if args.out.exists():
        ap.error("use a new output directory")
    if args.reference and not all((args.reference / f"{rid}.npz").is_file() for rid in ids):
        ap.error("missing reference file for one or more recordings")
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    solver = SCAR(args.smplx, device="cuda", batch_size=args.batch_size)
    pairs = [InterXPair.load(args.data, rid) for rid in ids]
    if any(p.n_frames < args.frames for p in pairs):
        ap.error("one or more recordings are too short for this prefix")
    results = solver.retarget_batch(pairs, n_frames=args.frames)
    for rid, result in zip(ids, results, strict=True):
        if len(result) != args.frames or result.metadata["recording_id"] != rid:
            raise RuntimeError(f"Unexpected solver output for {rid}")
        result.save(args.out / f"{rid}.npz")
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(seconds=elapsed, recordings=len(ids), frames=len(ids) * args.frames,
                          clips_per_second=len(ids) / elapsed, qps=solver.qp_count, fallbacks=solver.fallback_count)))
    if args.reference:
        check_outputs(args.out, args.reference, ids)


if __name__ == "__main__":
    main()
