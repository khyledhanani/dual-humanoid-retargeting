"""Convex quadratic programs with Clarabel."""
from __future__ import annotations

import clarabel
import numpy as np
import scipy.sparse as sp


def solve_qp(P: np.ndarray, c: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """argmin 1/2 x^T P x + c^T x  subject to  A x <= b.

    P must be symmetric positive semidefinite (only its upper triangle is read). Returns None unless Clarabel reports
    a (nearly) solved problem with a finite solution.
    """
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    solver = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(P)).tocsc(), c, sp.csc_matrix(A), b,
                                    [clarabel.NonnegativeConeT(len(b))], settings)
    solution = solver.solve()
    if solution.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        return None
    x = np.asarray(solution.x)
    return x if np.all(np.isfinite(x)) else None
