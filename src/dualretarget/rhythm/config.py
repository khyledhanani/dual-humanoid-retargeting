"""Rhythm IAMR settings.

Rhythm (arXiv 2603.02856v3, Sec. III-A and App. A) states only the four objective weights. Every other constant below
is this unofficial reproduction's inference, tagged ``inferred`` (docs/rhythm.md explains each).

Three optional corrections address faults of the literal method found when auditing it (docs/rhythm.md). They are
additions of this package, not part of Rhythm:

* ``line_search``: backtrack each SQP step with a feasibility-first acceptance rule instead of taking it in full;
* ``hold_stance_anchor``: anchor a stance foot once, at contact onset, instead of re-anchoring it every frame;
* ``finger_yield``: when measured fingers end inside the partner, re-solve the frame with those hands opened.

``RhythmConfig()`` enables all three. ``RhythmConfig.literal()`` turns them off: the method as published, with the
inferred settings below.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, kw_only=True)
class RhythmConfig:
    # objective, stated in App. A.2
    w_self: float = 2.0                  # App. A.2. Per-person interaction-mesh Laplacian term.
    w_inter: float = 10.0                # App. A.2. Cross-person edge term.
    w_reg: float = 0.1                   # App. A.2. |q_t - q_{t-1}|^2.
    lambda_rot: float = 0.1              # App. A.2. Link-orientation term (inside w_self).

    # objective, inferred (Sec. III-A gives the forms, not the values)
    omega_max: float = 1.0               # inferred. Cross-edge weight w_ij = omega_max exp(-gamma d_ij).
    gamma: float = 5.0                   # inferred. 1/m.
    laplacian_eps: float = 1e-4          # inferred. Laplacian weights 1 / (d + eps); paper: "normalized weights".

    # constraints, inferred (App. A.2 names eps_safe, eps_stick and delta without values)
    eps_safe: float = 0.0                # inferred. m of allowed penetration (rows: phi + J dq >= -eps_safe).
    eps_stick: float = 0.002             # inferred. m per frame and axis for a foot in strict contact.
    activation_distance: float = 0.08    # inferred. m: floor and collision rows are built within this distance.
    trust_root_linear: float = 0.06      # inferred. Per-coordinate step box (m); the paper bounds |dq|_2 <= delta.
    trust_root_angular: float = 0.10     # inferred. rad.
    trust_joint: float = 0.18            # inferred. rad.
    support_height: float = 0.08         # inferred (SCAR's value). Strict foot contact: ankle within this of its
    support_speed: float = 0.25          # inferred (SCAR's value). lowest height and slower than this (m/s).
    tree_exclude: int = 3                # inferred (SCAR's value). Self-collision pairs this close in the tree skip.
    max_floor_rows: int = 128            # inferred (SCAR's value).

    # solver, inferred
    iters_first_frame: int = 30          # inferred. The paper's Algorithm 1 shows one QP per frame.
    iters_per_frame: int = 8             # inferred.
    step_tol: float = 1e-4               # inferred. Stop when |dq| is below this.
    elastic_quadratic: float = 1e4       # inferred. Slack penalty of the fallback QP (only if the hard QP is
    elastic_linear: float = 50.0         # inferred. infeasible; the paper does not say what happens then).
    dt: float = 0.02                     # inferred. 50 Hz; the paper does not state its rate.

    # reporting
    valid_tol: float = 0.005             # A frame is valid if every row is within this of its bound (SCAR's 5 mm).

    # corrections (additions of this package; see module docstring)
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
