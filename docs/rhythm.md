# Rhythm IAMR as implemented

Source: Chen et al., "Rhythm: Learning Interactive Whole-Body Control for Dual Humanoids", arXiv 2603.02856,
Sec. IV-A and App. V-A. No code is released. Code: `src/dualretarget/rhythm/` (`config.py` holds every constant).

## Stated in the paper, implemented as stated

| item | paper | here |
|---|---|---|
| objective | J = w_self J_self + w_inter J_inter + w_reg J_reg | same; ‖e‖² = J |
| weights | w_self 2.0, w_inter 10.0, w_reg 0.1, λ_rot 0.1 | same |
| J_self | Σ_k ‖ℒ(f(q^k)) − ℒ(P_ind^k)‖² + λ_rot Σ_b ‖θ_b(q^k) ⊖ θ̂_b^src‖² | same; geodesic residual log(R R̂ᵀ), Jacobian J_l⁻¹(φ) J_ω |
| J_inter | Σ_{(i,j)∈E_inter} ω_ij ‖(f_i(q¹) − f_j(q²)) − (p_uni,i¹ − p_uni,j²)‖² | same |
| stiffness | ω_ij = ω_max e^(−γ d_ij) | same, d_ij in the unified scale |
| J_reg | ‖q_t − q_{t−1}‖² | tangent-space difference |
| scaling | s_k = h_robot / h_raw^k, P_ind = s_k P_raw; s_uni = (s_1 + s_2)/2, P_uni = s_uni P_raw | same |
| constraints | joint limits; J_col Δq ≥ −φ − ε_safe; ‖J_foot Δq‖ ≤ ε_stick for feet in strict contact; ‖Δq‖ ≤ δ | same (norms as boxes, below) |
| solver | frame-by-frame SQP from q_nom, warm-started from q_{t−1} | same |

## Not stated in the paper: this reproduction's choices

1. **Keypoints.** There are 21 per person: 15 body joints of the Inter-X skeleton, plus palm, index and thumb points
   per hand. Each is a fixed point on a G1 link (`rhythm/keypoints.py`).
2. **h_raw, h_robot.** h_raw is the standing pelvis height (90th percentile over the recording); h_robot is the G1's
   0.793 m. The floor is the 5th percentile of both people's ankle heights.
3. **Laplacian weights c_ij.** Inverse-distance weights 1/(d + 10⁻⁴), normalised over Delaunay neighbours, computed from
   the source keypoints and applied to both bodies (as in holosoma_retargeting).
4. **Graphs.** The self graph is a per-person Delaunay tetrahedralisation of P_ind each frame. E_inter is the set of
   cross-person edges of the joint Delaunay tetrahedralisation of P_uni, rebuilt each frame.
5. **Stiffness.** ω_max = 1 and γ = 5 m⁻¹, so stiffness halves every 14 cm.
6. **Orientation links B.** pelvis, torso_link and both ankle_roll_links. Their G1 zero-pose frames and SMPL-X rest
   frames are both world-aligned (checked in `tests/test_robot.py`). Targets come from the SMPL-X global rotations,
   interpolated geodesically to 50 Hz.
7. **Collision.** Floor, robot-robot and self rows, with ε_safe = 0, built within 8 cm.
8. **Strict foot contact.** The ankle keypoint is within 8 cm of that person's lowest ankle height and slower than
   0.25 m/s. Stick applies when a foot is in contact at both t−1 and t, as |p_foot(q) − anchor|∞ ≤ 2 mm.
9. **Trust region.** A box per coordinate: 0.06 m root linear, 0.10 rad root angular, 0.18 rad joints.
10. **Iterations.** Up to 30 on the first frame and 8 afterwards; stop when ‖Δq‖ < 10⁻⁴.
11. **QP.** Clarabel. If the hard QP is infeasible, the floor, collision and stick rows get per-row slack (penalty
    50ξ + ½·10⁴ξ²); these frames are counted in `diagnostics["elastic"]`.
12. **Hands.** The measured Inter-X finger pose, mapped to Inspire actuation, is an input. Rhythm optimises no fingers.

## Corrections (on by default; `RhythmConfig.literal()` turns them off)

An audit of the literal method found three faults. All three come from the choices above, not from the paper's
formulation:

* **A. `line_search`.** Taking every full SQP step lets a linearised collision row overshoot: a step under the
  0.18 rad trust box can land inside the partner, and nothing undoes it.
  - The fix backtracks with ζ = 2^−k, k = 0..6, using SCAR's feasibility-first acceptance rule with a 1 mm tolerance.
  - V covers the floor, collision and stick rows.
* **B. `hold_stance_anchor`.** Re-anchoring a stance foot every frame to where it ended spends the 2 mm stick
  tolerance again each frame, so a planted foot creeps.
  - The fix sets the anchor once, at contact onset, and holds it until contact ends.
* **C. `finger_yield`.** Where a person grips a limb thinner than the G1 link the fingers close on, the measured grip
  passes through the link. No body motion can fix that, so the hard QP becomes infeasible.
  - The fix triggers when a frame ends more than 1 mm inside with finger geoms involved.
  - It re-solves the frame with only those hands blended towards the open hand, α = 0.25, 0.5, 0.75, 1.
  - It keeps the first feasible α (else the least violating) and records α in `diagnostics["yield"]`.

Effect on 20 Inter-X contact windows (`docs/results.md`):

| | literal | corrected |
|---|---|---|
| MPD, mean of per-recording max | 9.4 mm | 1.0 mm |
| worst-recording penetration share | 96% | 0% |
| frames valid | 95% | 100% |
| pair drift (mean horizontal offset of the pair centroid) | 11.3 cm | 5.3 cm |
| CIE / NGE / C-F1 | 6.36 / 6.16 / 55.6 | 6.35 / 6.14 / 55.8 |

The contact metrics are unchanged. The remaining drift is a property of the formulation: every term is invariant to
moving both robots together, and only feet in contact hold the pair in place.
