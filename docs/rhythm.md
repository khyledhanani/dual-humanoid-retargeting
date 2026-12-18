# Rhythm IAMR as implemented (unofficial reproduction)

Source: Chen et al., "Rhythm: Learning Interactive Whole-Body Control for Dual Humanoids", arXiv 2603.02856v3:
Sec. III-A and App. A (Algorithm 1). The project page lists the code as "Coming Soon". The authors did not write or
review this implementation; it was rebuilt from the paper text. Code: `src/dualretarget/rhythm/`. `config.py` holds
every constant and marks each one as stated in the paper or `inferred`.

Rhythm's paper gives the formulation and the four objective weights. It does not give the other constants: the
keypoints, the graph construction, the Laplacian weights, the stiffness parameters, the constraint tolerances, the
trust region size or the iteration scheme. Most of what makes this implementation run is therefore our inference, and
it is listed below.

## Stated in the paper, implemented as stated

| item | paper | here |
|---|---|---|
| objective | J = w_self J_self + w_inter J_inter + w_reg J_reg (App. A.2) | same; ‖e‖² = J |
| weights | w_self 2.0, w_inter 10.0, w_reg 0.1, λ_rot 0.1 (App. A.2) | same |
| J_self | Σ_k ‖ℒ(f(q^k)) − ℒ(P_ind^k)‖² + λ_rot Σ_{b∈B_k} ‖θ_b(q^k) ⊖ θ̂_b^src‖² (Sec. III-A, App. A.2) | same; geodesic residual log(R R̂ᵀ), Jacobian J_l⁻¹(φ) J_ω |
| Laplacian | ℒ(p_i) = p_i − Σ_{j∈N(i)} c_ij p_j, with "normalized weights" c_ij (Sec. III-A) | form as stated; weights inferred (below) |
| J_inter | Σ_{(i,j)∈E_inter} ω_ij ‖(f_i(q¹) − f_j(q²)) − (p_uni,i¹ − p_uni,j²)‖² (App. A.2) | same |
| stiffness | ω_ij = ω_max e^(−γ d_ij), d_ij the source distance (Sec. III-A) | form as stated; values inferred |
| J_reg | ‖q_t − q_{t−1}‖² (App. A.2) | tangent-space difference |
| scaling | s_k = h_robot / h_raw^k, P_ind = s_k P_raw; s_uni = (s_1 + s_2)/2, P_uni = s_uni P_raw (App. A.1) | same; heights inferred |
| E_inter | detected each frame from P_uni (Alg. 1) | same |
| constraint types | joint limits; J_col Δq ≥ −φ − ε_safe over the active collision pairs; zero-velocity foot constraint ‖J_foot Δq‖ ≤ ε_stick for feet in strict contact; trust region ‖Δq‖₂ ≤ δ (App. A.2) | same types; tolerances and norms inferred |
| solver | frame by frame, q_0 = q_nom, each frame starting from q_{t−1} (Alg. 1) | same |

## Not stated in the paper: our inferences

1. **Keypoints.** There are 21 per person: 15 body joints of the Inter-X skeleton, plus palm, index and thumb points
   per hand. Each is a fixed point on a G1 link (`rhythm/keypoints.py`). The paper says only "the agents' key joints".
2. **Heights.** h_raw is the standing pelvis height (90th percentile over the recording), and h_robot is the G1's
   0.793 m pelvis height. The paper says "height" without defining it. The floor is the 5th percentile of both
   people's ankle heights.
3. **Laplacian weights c_ij.** Inverse-distance weights 1/(d + 10⁻⁴), normalised over Delaunay neighbours, computed from
   the source keypoints and applied to both bodies (as in holosoma_retargeting).
4. **Graphs.** The self graph is a per-person Delaunay tetrahedralisation of P_ind each frame. E_inter is the set of
   cross-person edges of the joint Delaunay tetrahedralisation of P_uni, rebuilt each frame. The paper cites the
   volumetric interaction-mesh formalism but does not say how the mesh is built.
5. **Stiffness.** ω_max = 1 and γ = 5 m⁻¹, so stiffness halves every 14 cm.
6. **Orientation links B.** pelvis, torso_link and both ankle_roll_links. Their G1 zero-pose frames and SMPL-X rest
   frames are both world-aligned (checked in `tests/test_robot.py`). Targets come from the SMPL-X global rotations,
   interpolated geodesically to 50 Hz. The paper says "key links".
7. **Collision.** Floor, robot-robot and self rows, with ε_safe = 0, built within 8 cm. Self pairs within 3 tree edges
   are skipped, as in SCAR.
8. **Strict foot contact.** The ankle keypoint is within 8 cm of that person's lowest ankle height and slower than
   0.25 m/s (SCAR's thresholds). Stick applies when a foot is in contact at both t−1 and t, as
   |p_foot(q) − anchor|∞ ≤ ε_stick = 2 mm per axis. The paper says "detected from source motion".
9. **Trust region.** A box per coordinate: 0.06 m root linear, 0.10 rad root angular, 0.18 rad joints. The paper
   bounds ‖Δq‖₂ ≤ δ with no value. A box keeps the QP linear-constrained.
10. **Iterations.** Up to 30 SQP iterations on the first frame and 8 afterwards, stopping when ‖Δq‖ < 10⁻⁴. The paper
    calls the method SQP, but its Algorithm 1 shows a single QP solve per frame.
11. **Infeasible QPs.** If the hard QP is infeasible, the floor, collision and stick rows get per-row slack (penalty
    50ξ + ½·10⁴ξ²). These frames are counted in `diagnostics["elastic"]`. The paper does not say what happens then.
12. **Hands.** The measured Inter-X finger pose, mapped to Inspire actuation, is an input. The paper does not retarget
    fingers.
13. **Frame rate.** 50 Hz. The paper does not state its rate.

## Deviations: where we differ from what the paper states

1. **QP solver.** The paper uses CVXPY with OSQP. Here Clarabel is called directly: same optimum, tighter constraint
   satisfaction.
2. **Trust-region norm.** A per-coordinate box instead of the 2-norm (inference 9).
3. **Iterations per frame.** Several SQP iterations instead of Algorithm 1's single QP (inference 10).

## Corrections (on by default; `RhythmConfig.literal()` turns them off)

These are additions of this package, not part of Rhythm. An audit of the literal method found three faults, and all
three come from the inferred settings above, not from the paper's formulation:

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
