"""Run a method on the 24 Inter-X windows of benchmarks/interx_contact24.json and score them (docs/results.md).

    python examples/benchmark.py scar   --data ~/data/inter-x --smplx ~/models/smplx --out bench/scar
    python examples/benchmark.py rhythm --data ~/data/inter-x --smplx ~/models/smplx --out bench/rhythm
    python examples/benchmark.py rhythm --literal ...

Each recording is solved from its first frame to the end of its window and scored on the window only.
A window takes 0.5-1.5 min to solve and up to half a minute to score, per worker. Workers default to one per core;
each needs 1-2 GB of RAM, so lower --workers on a small machine.
"""
import argparse
import json
import time
from pathlib import Path

WINDOWS = Path(__file__).resolve().parents[1] / "benchmarks" / "interx_contact24.json"


_WORKER = {}


def setup(a):
    """Once per worker process: the body models and the solver (reused for every window it handles)."""
    from dualretarget import SCAR, Rhythm, RhythmConfig, SMPLXBody
    _WORKER["body"] = body = SMPLXBody(a.smplx)
    _WORKER["solver"] = (SCAR(smplx_model=body, device=a.device, batch_size=a.batch_size) if a.method == "scar"
                         else Rhythm(RhythmConfig.literal() if a.literal else None))


def run(task):
    from dualretarget import InterXPair
    from dualretarget.metrics import evaluate
    from dualretarget.result import RetargetResult
    w, a = task
    path = Path(a.out) / f"{w['recording_id']}.npz"
    pair = InterXPair.load(a.data, w["recording_id"])
    body = _WORKER["body"]
    if path.exists():
        result = RetargetResult.load(path)
    else:
        result = _WORKER["solver"].retarget(pair, n_frames=w["start"] + w["frames"])
        result.save(path)
    if a.solve_only:
        return len(result)
    window = result.frames(w["start"])
    row = evaluate(window, pair, body, neutral_source_hands=a.flat_source)
    row.update(category=w["category"], start=w["start"])
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    return row


def main():
    from dualretarget.metrics import summarize
    from dualretarget.parallel import default_workers, run_parallel
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=("scar", "rhythm"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True, help="needed by SCAR and by the metrics")
    ap.add_argument("--out", required=True)
    ap.add_argument("--literal", action="store_true", help="Rhythm as published")
    ap.add_argument("--flat-source", action="store_true", help="score against the flat-hand source (paper convention)")
    ap.add_argument("--workers", type=int, default=default_workers(), help="parallel processes (default: one per core)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--solve-only", action="store_true",
                    help="time initialization, loading, retargeting and saving with a fresh output directory")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    windows = json.loads(WINDOWS.read_text())["windows"]
    if a.solve_only and any((Path(a.out) / f"{w['recording_id']}.npz").exists() for w in windows):
        ap.error("--solve-only requires a fresh output directory to prevent timing cached results")
    start = time.perf_counter()
    if a.device == "cuda":
        if a.method != "scar":
            ap.error("--device cuda requires scar")
        import torch

        from dualretarget import InterXPair
        torch.set_num_threads(1)
        setup(a)
        pending = [w for w in windows if not (Path(a.out) / f"{w['recording_id']}.npz").exists()]
        pairs = [InterXPair.load(a.data, w["recording_id"]) for w in pending]
        lengths = [w["start"] + w["frames"] for w in pending]
        for result in _WORKER["solver"].retarget_batch(pairs, n_frames=lengths):
            result.save(Path(a.out) / f"{result.metadata['recording_id']}.npz")
        if a.solve_only:
            solver = _WORKER["solver"]
            print(json.dumps(dict(seconds=time.perf_counter() - start, frames=sum(lengths),
                                  qps=solver.qp_count, fallbacks=solver.fallback_count)))
            return
        rows = [run((w, a)) for w in windows]
    else:
        rows = list(run_parallel(run, [(w, a) for w in windows], a.workers, setup, (a,), ordered=True))
    if a.solve_only:
        print(json.dumps(dict(seconds=time.perf_counter() - start, frames=sum(rows), workers=a.workers)))
        return
    summary = {group: summarize([r for r in rows if (r["category"] == "Handshake") == (group == "handshake")])
               for group in ("contact", "handshake")}
    print(json.dumps(summary, indent=1))
    (Path(a.out) / "scores.json").write_text(json.dumps(dict(recordings=rows, summary=summary), indent=1))


if __name__ == "__main__":
    main()
