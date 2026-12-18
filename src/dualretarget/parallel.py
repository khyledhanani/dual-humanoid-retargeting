"""Run independent recordings in parallel worker processes, one recording per process at a time.

Each recording is solved frame by frame, and each frame starts from the previous frame's solution, so a recording is
inherently sequential. Different recordings are independent, so throughput scales with the number of CPU cores. Each
worker is limited to one BLAS / OpenMP / torch thread: the per-frame problems are small, so extra threads per worker
only compete for the same cores.
"""
from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                    "NUMEXPR_NUM_THREADS")


def default_workers() -> int:
    """One worker per physical core (assumes two hardware threads per core)."""
    return max(1, (os.cpu_count() or 2) // 2)


def _init(initializer: Callable | None, initargs: tuple) -> None:
    import torch
    torch.set_num_threads(1)
    if initializer is not None:
        initializer(*initargs)


def run_parallel(fn: Callable, tasks: Iterable, workers: int, initializer: Callable | None = None,
                 initargs: tuple = (), ordered: bool = False) -> Iterator:
    """Yield ``fn(task)`` for every task from ``workers`` single-threaded processes.

    Results come in completion order, or in task order with ``ordered``.

    ``fn``, ``initializer`` and the tasks must be picklable (module-level functions, plain data). Worker processes are
    started with "spawn" on every platform; they inherit the one-thread limits set here.
    """
    for var in THREAD_VARIABLES:
        os.environ[var] = "1"
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(initializer, initargs)) as pool:
        futures = [pool.submit(fn, t) for t in tasks]
        for f in (futures if ordered else as_completed(futures)):
            yield f.result()
