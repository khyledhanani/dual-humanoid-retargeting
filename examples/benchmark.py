"""Run a method on the 24 Inter-X windows of benchmarks/interx_contact24.json and score them (docs/results.md).

    python examples/benchmark.py scar   --data ~/data/inter-x --smplx SMPLX_NEUTRAL.npz --out bench/scar
    python examples/benchmark.py rhythm --data ~/data/inter-x --smplx SMPLX_NEUTRAL.npz --out bench/rhythm
    python examples/benchmark.py rhythm --literal ...

Each recording is solved from its first frame to the end of its window and scored on the window only.
SCAR takes 1-5 min per window on one CPU core, Rhythm somewhat less.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

WINDOWS = Path(__file__).resolve().parents[1] / "benchmarks" / "interx_contact24.json"


def run(task):
    import torch
    torch.set_num_threads(1)
    from dualretarget import SCAR, InterXPair, Rhythm, RhythmConfig, SMPLXBody
    from dualretarget.metrics import evaluate
    from dualretarget.result import RetargetResult
    w, a = task
    path = Path(a.out) / f"{w['recording_id']}.npz"
    pair = InterXPair.load(a.data, w["recording_id"])
    body = SMPLXBody(a.smplx)
    if path.exists():
        result = RetargetResult.load(path)
    else:
        solver = SCAR(smplx_model=body) if a.method == "scar" else Rhythm(RhythmConfig.literal() if a.literal else None)
        result = solver.retarget(pair, n_frames=w["start"] + w["frames"])
        result.save(path)
    window = result.frames(w["start"])
    row = evaluate(window, pair, body, neutral_source_hands=a.flat_source)
    row.update(category=w["category"], start=w["start"])
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    return row


def main():
    from dualretarget.metrics import summarize
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=("scar", "rhythm"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True, help="needed by SCAR and by the metrics")
    ap.add_argument("--out", required=True)
    ap.add_argument("--literal", action="store_true", help="Rhythm as published")
    ap.add_argument("--flat-source", action="store_true", help="score against the flat-hand source (paper convention)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    windows = json.loads(WINDOWS.read_text())["windows"]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(run, [(w, a) for w in windows]))
    summary = {group: summarize([r for r in rows if (r["category"] == "Handshake") == (group == "handshake")])
               for group in ("contact", "handshake")}
    print(json.dumps(summary, indent=1))
    (Path(a.out) / "scores.json").write_text(json.dumps(dict(recordings=rows, summary=summary), indent=1))


if __name__ == "__main__":
    main()
