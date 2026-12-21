"""Measure warm SCAR solve throughput on repeated, independently solved Inter-X prefixes.

The timer excludes source preparation and includes reference result construction.
GPU memory samples include Warp and other processes sharing the card.
"""

import argparse
import json
import multiprocessing as mp
import threading
import time
from dataclasses import replace

import numpy as np
import torch

from dualretarget import SCAR, SCARGPU, InterXPair
from dualretarget.parallel import run_parallel

_CPU = {}


def init_cpu(barrier):
    _CPU["barrier"] = barrier


def cpu_worker(args):
    # Each worker times one prepared copy of every input, starting together.
    solver = SCAR(args.smplx)
    sources = [solver.prepare(InterXPair.load(args.data, rid), args.frames) for rid in args.recordings]
    hands = np.tile(solver.robot.hands.open_pose, (args.frames, 2, 1))
    solver.solve(replace(sources[0], slots=sources[0].slots[:2]), hands[:2])
    _CPU["barrier"].wait(timeout=180)
    start = time.perf_counter()
    for src in sources:
        solver.solve(src, hands)
    return time.perf_counter() - start


def cpu_control(args):
    n = args.cpu_workers
    barrier = mp.get_context("spawn").Barrier(n)
    elapsed = max(run_parallel(cpu_worker, [args] * n, n, init_cpu, (barrier,)))
    return dict(workers=n, unique_inputs=len(set(args.recordings)), frames=args.frames, seconds=elapsed,
                clips_per_second=n * len(args.recordings) / elapsed)


def measure(solver, sources, batch):
    inputs = [sources[i % len(sources)] for i in range(batch)]
    # Initialize Warp geometry and compile the kernels. The timed call captures its own graphs.
    warm = [replace(s, slots=s.slots[:2]) for s in inputs]
    solver.solve_batch(warm)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            free, total = torch.cuda.mem_get_info()
            peak[0] = max(peak[0], total - free)
            stop.wait(0.05)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        qps, fallbacks = solver.qp_count, solver.fallback_count
        start = time.perf_counter()
        results = solver.solve_batch(inputs)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
    finally:
        stop.set()
        thread.join()
    copies = [(r, results[i % len(sources)]) for i, r in enumerate(results) if i >= len(sources)]
    return dict(
        batch=batch,
        unique_inputs=min(batch, len(sources)),
        replica_max_abs_qpos=max((float(np.max(abs(r.qpos - ref.qpos))) for r, ref in copies), default=None),
        replica_diagnostic_mismatches=sum(
            any(not np.array_equal(v, ref.diagnostics[k]) for k, v in r.diagnostics.items()) for r, ref in copies
        ),
        frames=len(results[0]),
        seconds=seconds,
        clips_per_second=batch / seconds,
        peak_torch_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        peak_device_used_mib=peak[0] / 2**20,
        qps=solver.qp_count - qps,
        fallbacks=solver.fallback_count - fallbacks,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--recordings", nargs="+", default=["G056T000A000R003", "G002T000A000R000"])
    ap.add_argument("--frames", type=int, default=252)
    ap.add_argument("--batches", type=int, nargs="+", default=[128, 256])
    ap.add_argument("--cpu-workers", type=int, default=0,
                    help="run just the prepared CPU control using this many single-threaded workers")
    args = ap.parse_args()
    if args.frames < 1 or args.cpu_workers < 0 or min(args.batches) < 1:
        ap.error("frames and batch sizes must be positive, cpu-workers must be nonnegative")
    if len(set(args.recordings)) != len(args.recordings):
        ap.error("list each recording once, the benchmark repeats them to fill the batch")
    if args.cpu_workers:
        print(json.dumps(cpu_control(args)))
        return
    torch.set_num_threads(1)
    solver = SCARGPU(args.smplx, batch_size=max(args.batches))
    pairs = [InterXPair.load(args.data, rid) for rid in args.recordings]
    sources = solver.prepare_batch(pairs, args.frames)
    for batch in args.batches:
        print(f"Measuring {batch} x {args.frames} frames", flush=True)
        print(json.dumps(measure(solver, sources, batch)), flush=True)


if __name__ == "__main__":
    main()
