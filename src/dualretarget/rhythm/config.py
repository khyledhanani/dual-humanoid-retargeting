"""Rhythm IAMR settings.

The weights w_self, w_inter, w_reg and lambda_rot are Rhythm's (arXiv 2603.02856, App. V-A). The paper does not state
the other constants; the values below are this reproduction's choices (docs/rhythm.md lists each with its reason).

Three optional corrections address faults of the literal method found when auditing it (docs/rhythm.md):

* ``line_search``: backtrack each SQP step with a feasibility-first acceptance rule instead of taking it in full;
* ``hold_stance_anchor``: anchor a stance foot once, at contact onset, instead of re-anchoring it every frame;
* ``finger_yield``: when measured fingers end inside the partner, re-solve the frame with those hands opened.

``RhythmConfig()`` enables all three. ``RhythmConfig.literal()`` is the method as published, with none of them.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RhythmConfig:
    # objective (App. V-A)
    w_self: float = 2.0                  # per-person interaction-mesh Laplacian term
    w_inter: float = 10.0                # cross-person edge term
    w_reg: float = 0.1                   # |q_t - q_{t-1}|^2
    lambda_rot: float = 0.1              # link-orientation term (inside w_self)
    # not stated in the paper (this reproduction's choices)
    omega_max: float = 1.0               # cross-edge weight w_ij = omega_max exp(-gamma d_ij)
    gamma: float = 5.0                   # 1/m
    laplacian_eps: float = 1e-4          # inverse-distance Laplacian weights 1 / (d + eps)
    eps_safe: float = 0.0                # m of allowed penetration (rows: phi + J dq >= -eps_safe)
    eps_stick: float = 0.002             # m per frame and axis for a foot in strict contact
    activation_distance: float = 0.08    # m: floor and collision rows are built within this distance
    trust_root_linear: float = 0.06      # per-coordinate step box (m)
    trust_root_angular: float = 0.10     # rad
    trust_joint: float = 0.18            # rad
    iters_first_frame: int = 30
    iters_per_frame: int = 8
    step_tol: float = 1e-4               # stop when |dq| is below this
    support_height: float = 0.08         # strict foot contact: ankle within this of its lowest height ...
    support_speed: float = 0.25          # ... and slower than this (m/s)
    valid_tol: float = 0.005             # reporting: a frame is valid if every row is within this of its bound
    elastic_quadratic: float = 1e4       # slack penalty of the fallback QP (used only if the hard QP is infeasible)
    elastic_linear: float = 50.0
    tree_exclude: int = 3                # self-collision pairs at most this many kinematic edges apart are skipped
    max_floor_rows: int = 128
    dt: float = 0.02
    # corrections (see module docstring)
    line_search: bool = True
    hold_stance_anchor: bool = True
    finger_yield: bool = True
    acceptance_tol: float = 0.001        # m, feasibility tolerance of the line search and finger yield
    violation_tol: float = 1e-6
    backtracking_steps: int = 7          # step sizes 1, 1/2, ..., 1/64
    yield_alphas: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)

    def __post_init__(self):
        if self.finger_yield and not self.hold_stance_anchor:
            raise ValueError("finger_yield requires hold_stance_anchor")

    @classmethod
    def literal(cls, **overrides) -> RhythmConfig:
        """Rhythm as published: full SQP steps, per-frame stance re-anchoring, measured fingers imposed."""
        return replace(cls(line_search=False, hold_stance_anchor=False, finger_yield=False), **overrides)

    @property
    def step_sizes(self) -> list[float]:
        return [2.0 ** -k for k in range(self.backtracking_steps)]
