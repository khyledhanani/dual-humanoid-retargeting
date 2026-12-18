"""SCAR settings.

Each field is tagged with its source, so it is clear what comes from OmniInteract (arXiv 2610.26043v2) and what is
this unofficial reproduction's inference:

* ``Table 4`` / ``Table 5`` / ``App. A.x`` / ``Alg. 1``: stated in the paper at that place, used unchanged;
* ``inferred``: the paper does not state it; the value is our choice (docs/scar.md explains each).
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _region_weights():
    # (w_pos, w_normal) per region type, Table 5 (inherited from UMR); left and right share weights.
    return {"Torso": (20, 5), "Hips": (20, 0), "Head": (1, 1), "Hand": (10, 1), "Foot": (10, 1), "Arm": (10, 5),
            "ForeArm": (10, 5), "UpLeg": (10, 5), "Leg": (10, 5), "Shoulder": (0, 0.5), "UpperArm": (0, 0.1)}


@dataclass(frozen=True, kw_only=True)
class SCARConfig:
    # objective weights (Eq. 10)
    lambda_contact: float = 2000.0       # Table 4. Contact-interface term.
    lambda_context: float = 100.0        # Table 4. Near-field context term.
    lambda_temporal: float = 0.02        # Table 4. Temporal term (Eq. 18, scaled by 1/dt^2).
    lambda_foot: float = 50.0            # Table 4. Stance-foot anchoring.
    region_weights: dict = field(default_factory=_region_weights)  # Table 5.

    # SQP (Eq. 20)
    damping: float = 0.01                # Table 4. mu, damping of the Gauss-Newton Hessian.
    slack_weight: float = 1e4            # Table 4. Quadratic penalty on constraint slack.
    trust_region: float = 0.12           # Table 4. Per-coordinate step bound (m or rad).
    max_joint_speed: float = 8.0         # Table 4. rad/s.
    max_root_angular_speed: float = 4.0  # Table 4. rad/s.
    max_root_linear_speed: float = 2.0   # Table 4. m/s.
    iters_first_frame: int = 30          # Table 4.
    iters_per_frame: int = 8             # Table 4.
    backtracking_steps: int = 7          # Table 4. Step sizes 2^-k, k = 0..6.
    acceptance_tol: float = 0.005        # App. A.2. m: a state is feasible when no row is violated by more than this.
    envelope_fraction: float = 0.9       # App. A.2. Rows within envelope_fraction * acceptance_tol stay protected.
    step_tol: float = 1e-6               # Alg. 1. Stop the frame when |dq|_inf is below this.
    violation_tol: float = 1e-6          # inferred. "Unchanged violation" in the infeasible acceptance rule; the
    #                                      paper says only "within numerical tolerance".
    dt: float = 0.02                     # inferred. The paper's sources are 30 Hz; this package works at 50 Hz.

    # geometric constraints (App. A.2)
    floor_activation: float = 0.04       # Table 4.
    collision_activation: float = 0.04   # Table 4.
    floor_margin: float = -0.002         # App. A.2.
    collision_margin: float = -0.003     # App. A.2.
    max_floor_rows: int = 128            # Table 4 ("maximum active floor samples").
    tree_exclude: int = 3                # App. A.2. Same-robot body pairs within this many tree edges are skipped.

    # source: contact interface and near-field context (Eqs. 12-17)
    tau_in: float = 0.02                 # Table 4. m: a new contact pair must be closer than this.
    tau_out: float = 0.03                # Table 4. m: a retained pair is kept while closer than this.
    contact_budget: int = 128            # Table 4.
    context_budget: int = 128            # Table 4. Shared by both people.
    context_radius: float = 0.15         # Table 4. r_n.
    context_sigma: float = 0.06          # Table 4. sigma_n.
    context_neighbours: int = 6          # Table 4. K.

    # source: foot support (App. A.2)
    support_height: float = 0.08         # App. A.2. m above the lowest foot-joint height over the clip.
    support_speed: float = 0.25          # App. A.2. m/s.

    # source: fingers
    neutral_source_hands: bool = True    # App. A.1 ("neutralizes finger articulation"). The flat SMPL-X hand is our
    #                                      reading of that. The paper's robot has no actuated hands; the Inspire hands
    #                                      here are held open by default (inferred).

    @property
    def envelope_tol(self) -> float:
        return self.envelope_fraction * self.acceptance_tol

    @property
    def step_sizes(self) -> list[float]:
        return [2.0 ** -k for k in range(self.backtracking_steps)]

    def region_weight(self, region_name: str) -> tuple[float, float]:
        """(w_pos, w_normal) of a region such as ``'L_ForeArm'``."""
        return self.region_weights[region_name.split("_", 1)[-1]]
