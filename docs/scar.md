# SCAR as implemented

Source: OmniInteract, arXiv 2610.26043, Sec. 3 and App. A.1-A.2. No SCAR or UMR code is public; this reproduction
follows the paper text. Code: `src/dualretarget/scar/` (`config.py` holds every constant).

## Problem

For each frame t, solve q*_t = argmin over q in C_phy of E_pose + λ_c E_contact + λ_n E_context + R_t (Eq. 10).

The variables are both robots' floating bases and 29 body joints: a 70-dimensional tangent update in MuJoCo's
free-joint tangent (world linear, body angular).

| term | definition | constants (`SCARConfig`) |
|---|---|---|
| E_pose (Eq. 11) | Σ_a Σ_{i∈I_pose^a} w_pos ‖x_i(q) − h_{t,i}‖² + w_nor ‖n_i(q) − n̂_{t,i}‖² | Table 5 region weights; ≤ 12 slots per region, fixed per person |
| E_contact (Eqs. 12-13) | Σ_{C_t} α ‖(x¹_i − x²_j) − (h¹_i − h²_j)‖² | λ_c 2000, τ_in / τ_out 0.02 / 0.03 m, budget 128 |
| E_context (Eqs. 14-17) | Σ β ‖L(x_i) − L(h_i)‖², L(p_i) = p_i − Σ_{j∈N(i)} ω_ij p_j over the other person | λ_n 100, budget 128, r_n 0.15 m, σ_n 0.06 m, K 6 |
| R_t (Eqs. 18-19) | λ_temp ‖(q ⊖ q*_{t−1}) / Δt‖² + λ_foot Σ_f (1/\|I_f\|) Σ ‖x_{f,i}(q) − x̄_{f,i}‖² | λ_temp 0.02, λ_foot 50, Δt 0.02 s |

Notes on each term:
- **Contact set.**
  - Candidates are the directed nearest neighbours 1→2 and 2→1 over all 4,096 slots, plus C_{t−1}.
  - A new pair needs ℓ ≤ τ_in; a retained pair needs ℓ ≤ τ_out.
  - Pairs are grouped by (region_i, region_j) and taken round robin, closest first, up to the budget.
  - α = clip((τ_out − ℓ)/(τ_out − τ_in), 0.1, 1), normalised.
- **Context set.**
  - Centres are slots of either person that are not contact endpoints and lie within r_n of the other person; the
    128 closest are kept.
  - N(i) is the nearest slot on the other person plus its ring in the correspondence graph, limited to the ≤ 6 closest
    within r_n.
  - The ω are Gaussian weights; β = exp(−ℓ² / 2r_n²), normalised.
- **Stance foot.**
  - A source foot supports when its SMPL-X foot joint is < 8 cm above that person's lowest foot-joint height over the
    solved frames and moves slower than 0.25 m/s.
  - At support onset, the 8 sole slots of that robot foot are recorded as anchors. They are held while support lasts.
- **Target normals.** n̂ = F_t F_0ᵀ R_z(90)ᵀ n_r0. This is the canonical robot normal, transported by the rotation of
  the slot's source triangle from the person's canonical mesh to frame t.

## SQP (Eq. 20)

Each iteration solves min ½‖e + JΔq‖² + (μ/2)‖Δq‖² + (λ_slack/2)‖ξ‖² with ξ ≥ 0, using Clarabel (μ 0.01,
λ_slack 1e4).
- Point Jacobians are J_p − [x − p_b]× J_r, and normal Jacobians are −[n]× J_r.
- The temporal block uses the Gauss-Newton identity.
- `tests/test_jacobians.py` checks every block against finite differences.

**Box.** Joint limits, ‖Δq‖∞ ≤ 0.12, and speed limits on (q ⊖ q*_{t−1}) + Δq: 8 rad/s for joints, 4 rad/s root
angular, 2 m/s root linear.

**Rows.** Every floor or collision row within 0.04 m gets ϕ + J_ϕ Δq ≥ m − ξ, with floor m = −2 mm and collision
m = −3 mm. A hard envelope ϕ + J_ϕ Δq ≥ m − 0.9ε (ε = 5 mm) applies:
- to every row, when the iterate is feasible;
- otherwise only to rows already inside the envelope.

**Line search.** Steps are q⁺ = q ⊕ ζΔq with ζ = 2^−k, k = 0..6. V is the worst row excess or speed excess; f is the
objective.
- From a feasible iterate (V ≤ ε), accept if V⁺ ≤ ε and f⁺ ≤ f.
- From an infeasible iterate, accept if V⁺ < V − 1e−6, or if V⁺ ≈ V and f⁺ ≤ f.

**Stopping.** A frame gets 30 iterations on the first frame and 8 afterwards. It stops early when no step is accepted,
the QP fails, or ‖Δq‖∞ < 1e−6. Every frame is kept; `diagnostics["valid"]` flags V ≤ ε.

**First frame.**
- Root position: the source pelvis, lifted by 0.793 m minus the person's standing pelvis height.
- Heading: the SMPL-X body's forward axis.
- Joints: the G1 zero pose.

## Source

- Standardisation (Eq. 8): s = H_robot / ((H1 + H2)/2), where H is each person's canonical mesh height (SMPL-X with
  their betas). The floor is the 2nd percentile of the per-frame lowest foot vertex. Nothing is re-centred.
- Source decoding uses neutral (flat) fingers, and the robots keep open hands (App. A.1). `SCARConfig.neutral_source_hands`
  and `retarget(hands=...)` change this.
- Frames are 50 Hz, linearly interpolated from Inter-X's 120 Hz.

## Deviations from the paper

None of these tunes behaviour; each is forced by missing code or by the robot.

1. **Correspondence.** UMR's learned deformation network is replaced by direct optimisation of the per-slot
   displacement field, with the same three losses (Chamfer, repulsion, edge smoothness).
   - Initialisation: a skeleton-guided map, plus a weak prior towards it.
   - Packaged table: coverage median 2.4 mm in both directions, and 97.3% of slots on an anatomically expected link.
     Every other slot lies within 4.2 cm of the joint between its link and an expected one.
   - Rebuild with `dualretarget build-correspondence` (about 10 min on a CPU). A rebuild reproduces the SMPL-X side
     exactly: the same faces, barycentrics, regions, neighbours, pose sets and foot slots. On the robot side it is not
     bit-identical, because the torch fit differs in the fifth digit. When the packaged table was rebuilt this way,
     97% of the robot points stayed within 1 mm of the packaged ones and 20 of the 4,096 moved by more than 1 cm. Those
     20 are around the pelvis, hips and torso, and 4 slots switched to a neighbouring link. The quality figures above
     were unchanged.
2. **Robot surface.** The surface is MuJoCo's collision geometry (mesh convex hulls), exterior parts only. The exception
   is the foot: the collision foot is four small spheres, so the convex hull of the visual foot mesh is used for the
   correspondence.
3. **Regions.** UpperArm is the proximal 30% of the shoulder-elbow bone and Arm the rest. Neck, jaw and eyes count as
   Head, and eyeball faces are not sampled.
4. **Floor rows** use each collision geom's exact signed distance to the floor plane, at most 128 rows per robot.
5. **Self-collision pairs** drop pairs within 3 tree edges (as in the paper) and also pairs inside one hand, since the
   fingers are inputs.
6. **Body model.** SMPLX_NEUTRAL is used with each subject's 10 Inter-X betas, although Inter-X fits are gendered.
7. **Frame rate.** The paper's sources are 30 Hz, and these are 50 Hz. Speed limits and the temporal term scale with
   Δt, but the iteration count and trust region are per frame.
8. **The speed excess in V** is the per-frame tangent displacement beyond v_max·Δt, compared with ε.
9. **Conflicting box bounds** are set to their midpoint. The first-frame pelvis height and the floor percentile are
   this reproduction's choices; the paper says only "source-derived".
10. **Metrics.** NGE is evaluated on every second frame.
