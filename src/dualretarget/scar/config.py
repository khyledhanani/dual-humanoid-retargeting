"""SCAR settings. Defaults are OmniInteract's (arXiv 2610.26043, Table 4, Table 5 and App. A)."""
from __future__ import annotations

from dataclasses import dataclass, field


def _region_weights():
    # (w_pos, w_normal) per region type (OmniInteract Table 5); left and right share weights.
    return {"Torso": (20, 5), "Hips": (20, 0), "Head": (1, 1), "Hand": (10, 1), "Foot": (10, 1), "Arm": (10, 5),
            "ForeArm": (10, 5), "UpLeg": (10, 5), "Leg": (10, 5), "Shoulder": (0, 0.5), "UpperArm": (0, 0.1)}


@dataclass(frozen=True)
class SCARConfig:
    # objective weights (Eq. 10)
    lambda_contact: float = 2000.0       # contact-interface term
    lambda_context: float = 100.0        # near-field context term
    lambda_temporal: float = 0.02        # temporal term (scaled by 1/dt^2)
    lambda_foot: float = 50.0            # stance-foot anchoring
    region_weights: dict = field(default_factory=_region_weights)
    # SQP
    damping: float = 0.01                # mu, Levenberg-Marquardt damping of the Gauss-Newton Hessian
    slack_weight: float = 1e4            # quadratic penalty on constraint slack
    trust_region: float = 0.12           # per-coordinate step bound (m or rad)
    max_joint_speed: float = 8.0         # rad/s
    max_root_angular_speed: float = 4.0  # rad/s
    max_root_linear_speed: float = 2.0   # m/s
    iters_first_frame: int = 30
    iters_per_frame: int = 8
    backtracking_steps: int = 7          # step sizes 1, 1/2, ..., 1/64
    acceptance_tol: float = 0.005        # m: a state is feasible when no row is violated by more than this
    envelope_fraction: float = 0.9       # rows within envelope_fraction * acceptance_tol stay protected
    step_tol: float = 1e-6
    violation_tol: float = 1e-6          # "unchanged violation" in the infeasible acceptance rule
    dt: float = 0.02                     # frame period (s); the reference rate of this package is 50 Hz
    # geometric constraints (App. A.2)
    floor_activation: float = 0.04
    collision_activation: float = 0.04
    floor_margin: float = -0.002
    collision_margin: float = -0.003
    max_floor_rows: int = 128
    tree_exclude: int = 3
    # source: contact interface and near-field context (Eqs. 12-17)
    tau_in: float = 0.02                 # m: a new contact pair must be closer than this
    tau_out: float = 0.03                # m: a retained pair is kept while closer than this
    contact_budget: int = 128
    context_budget: int = 128
    context_radius: float = 0.15         # r_n
    context_sigma: float = 0.06          # sigma_n
    context_neighbours: int = 6
    # source: foot support (App. A.2)
    support_height: float = 0.08         # m above the lowest foot-joint height
    support_speed: float = 0.25          # m/s
    # source: SCAR decodes the human with neutral (flat) fingers and drives open robot hands (App. A.1)
    neutral_source_hands: bool = True

    @property
    def envelope_tol(self) -> float:
        return self.envelope_fraction * self.acceptance_tol

    @property
    def step_sizes(self) -> list[float]:
        return [2.0 ** -k for k in range(self.backtracking_steps)]

    def region_weight(self, region_name: str) -> tuple[float, float]:
        """(w_pos, w_normal) of a region such as ``'L_ForeArm'``."""
        return self.region_weights[region_name.split("_", 1)[-1]]
