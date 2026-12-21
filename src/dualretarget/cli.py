"""Command line interface: ``dualretarget {retarget,evaluate,view,build-correspondence}``."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _progress(every: int):
    def callback(t, info):
        if every and t % every == 0:
            print(f"frame {t:5d}  violation {1000 * info['violation']:7.2f} mm  iters {info['iters']:2d}  "
                  f"{info['stop']}", flush=True)
    return callback


def _make_solver(a):
    if a.method == "scar":
        from .scar import SCAR, SCARConfig
        return SCAR(smplx_model=a.smplx, config=SCARConfig(), device=a.device, batch_size=a.batch_size)
    from .rhythm import Rhythm, RhythmConfig
    return Rhythm(RhythmConfig.literal() if a.literal else RhythmConfig(gamma=a.gamma))


_WORKER_SOLVER = None


def _init_worker(a) -> None:
    global _WORKER_SOLVER
    _WORKER_SOLVER = _make_solver(a)


def _retarget_one(job) -> str:
    from .human.interx import InterXPair
    a, rid, solver = job[0], job[1], job[2] if len(job) > 2 else _WORKER_SOLVER
    pair = InterXPair.load(a.data, rid)
    t0 = time.time()
    result = solver.retarget(pair, n_frames=a.frames, start=a.start, callback=_progress(a.log_every))
    path = result.save(Path(a.out) / f"{rid}_{result.method}.npz")
    return (f"{rid}: {len(result)} frames in {time.time() - t0:.0f} s, valid {100 * result.valid_fraction:.1f}%, "
            f"max penetration {1000 * result.max_penetration:.1f} mm -> {path}")


def cmd_retarget(a) -> None:
    if a.method == "scar" and not a.smplx:
        sys.exit("SCAR needs the SMPL-X models: --smplx folder/with/SMPLX_NEUTRAL.npz (+ SMPLX_MALE/FEMALE.npz)")
    if a.device == "cuda":
        if a.method != "scar":
            sys.exit("--device cuda requires scar")
        from .human.interx import InterXPair
        solver = _make_solver(a)
        pairs = [InterXPair.load(a.data, rid) for rid in a.recordings]
        for result in solver.retarget_batch(pairs, n_frames=a.frames, start=a.start):
            rid = result.metadata["recording_id"]
            path = result.save(Path(a.out) / f"{rid}_{result.method}.npz")
            print(f"{rid}: {len(result)} frames, valid {100 * result.valid_fraction:.1f}% -> {path}", flush=True)
        return
    workers = min(a.workers, len(a.recordings))
    if workers <= 1:
        solver = _make_solver(a)
        for rid in a.recordings:
            print(_retarget_one((a, rid, solver)), flush=True)
        return
    from .parallel import run_parallel
    for line in run_parallel(_retarget_one, [(a, rid) for rid in a.recordings], workers, _init_worker, (a,)):
        print(line, flush=True)


def cmd_evaluate(a) -> None:
    from .human.interx import InterXPair
    from .human.smplx import SMPLXBody
    from .metrics import evaluate, summarize
    from .result import RetargetResult
    body = SMPLXBody(a.smplx)
    rows = []
    for path in a.results:
        result = RetargetResult.load(path)
        pair = InterXPair.load(a.data, result.metadata["recording_id"], skeleton=False)
        row = evaluate(result, pair, body)
        rows.append(row)
        if row["cie_n"] and row["nge_n"]:
            print(f"{Path(path).name}: CIE {row['cie']:.2f}  NGE {row['nge']:.2f}  C-F1 {row['c_f1']:.1f}  "
                  f"MPD {row['mpd_mm']:.1f} mm", flush=True)
        else:
            print(f"{Path(path).name}: no source contact; MPD {row['mpd_mm']:.1f} mm", flush=True)
    summary = {m: summarize([r for r in rows if r["method"] == m]) for m in sorted({r["method"] for r in rows})}
    print(json.dumps(summary, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(dict(recordings=rows, summary=summary), indent=1))


def cmd_view(a) -> None:
    import mujoco.viewer

    from .result import RetargetResult
    from .robot.model import DualG1
    result = RetargetResult.load(a.result)
    robot = DualG1(visuals=True)
    period = 1.0 / (50 * a.speed)
    with mujoco.viewer.launch_passive(robot.model, robot.data) as viewer:
        t = 0
        while viewer.is_running():
            start = time.time()
            for r in (0, 1):
                robot.data.qpos[robot.hand_q[r]] = robot.hands.expand(result.hands[t, r])
            robot.set_state(*(x for r in (0, 1) for x in (result.root_pos[t, r], result.root_quat_xyzw[t, r],
                                                          result.joints[t, r])))
            viewer.sync()
            t = (t + 1) % len(result)
            time.sleep(max(0.0, period - (time.time() - start)))
            if t == 0 and not a.loop:
                break


def cmd_build(a) -> None:
    from .scar.build import build_correspondence
    report = build_correspondence(a.smplx, a.out, threads=a.threads)
    print(json.dumps({k: v for k, v in report.items() if k != "log"}, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dualretarget", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("retarget", help="retarget Inter-X recordings onto two G1 robots")
    p.add_argument("method", choices=("scar", "rhythm"))
    p.add_argument("recordings", nargs="+", help="Inter-X recording ids, e.g. G005T002A011R002")
    p.add_argument("--data", required=True, help="Inter-X root (holds motions/ and skeletons/)")
    p.add_argument("--smplx", help="folder with SMPLX_NEUTRAL/MALE/FEMALE.npz, or the neutral file (needed by SCAR)")
    p.add_argument("--out", default="results", help="output folder")
    p.add_argument("--start", type=int, default=0, help="first 50 Hz frame")
    p.add_argument("--frames", type=int, help="number of frames (default: to the end)")
    p.add_argument("--literal", action="store_true", help="Rhythm exactly as published (no corrections)")
    p.add_argument("--gamma", type=float, default=5.0, help="Rhythm cross-edge decay (1/m)")
    p.add_argument("--log-every", type=int, default=0, help="print solver progress every N frames")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=1,
                   help="solve this many recordings at once, one single-threaded process each (e.g. one per core)")
    p.set_defaults(func=cmd_retarget)

    p = sub.add_parser("evaluate", help="CIE / NGE / C-F1 / MPD of saved results")
    p.add_argument("results", nargs="+")
    p.add_argument("--data", required=True)
    p.add_argument("--smplx", required=True)
    p.add_argument("--json", help="also write per-recording rows and the summary here")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("view", help="play a result in the MuJoCo viewer")
    p.add_argument("result")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--loop", action="store_true")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser("build-correspondence", help="rebuild the SMPL-X <-> G1 surface correspondence (~8 min)")
    p.add_argument("--smplx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_build)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
