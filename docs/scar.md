# SCAR as implemented (unofficial reproduction)

Source: OmniInteract, arXiv 2610.26043v2: Sec. 3, App. A.1-A.2, Tables 4-5 and Algorithm 1; metrics in App. C.3.
The OmniInteract authors have released no SCAR code, and they did not write or review this implementation. It was
rebuilt from the paper text. UMR, the correspondence SCAR builds on, has official code that this package does not use
(deviation 1). Code: `src/dualretarget/scar/`. `config.py` holds every constant and tags each one with its
source in the paper, or as `inferred`.

This page has two parts. **How it works** summarises the method. **What is from the paper and what is inferred**
sorts every setting into three groups:
- stated in the paper and used unchanged;
- not stated, so inferred by us;
- different from what the paper states, because something the paper relies on is not available.

## How it works

For each frame t, solve q*_t = argmin over q in C_phy of E_pose + λ_c E_contact + λ_n E_context + R_t (Eq. 10).
The variables are both robots' floating bases and 29 body joints, a 70-dimensional tangent update in MuJoCo's
free-joint tangent (world linear, body angular).

| term | definition |
|---|---|
| E_pose (Eq. 11) | Σ_a Σ_{i∈I_pose^a} w_pos ‖x_i(q) − h_{t,i}‖² + w_nor ‖n_i(q) − n̂_{t,i}‖² |
| E_contact (Eqs. 12-13) | Σ_{C_t} α ‖(x¹_i − x²_j) − (h¹_i − h²_j)‖² |
| E_context (Eqs. 14-17) | Σ β ‖L(x_i) − L(h_i)‖², L(p_i) = p_i − Σ_{j∈N(i)} ω_ij p_j over the other person |
| R_t (Eqs. 18-19) | λ_temp ‖(q ⊖ q*_{t−1}) / Δt‖² + λ_foot Σ_f (1/\|I_f\|) Σ ‖x_{f,i}(q) − x̄_{f,i}‖² |

- **Contact set.**
  - Candidates are the directed nearest neighbours 1→2 and 2→1 over all 4,096 slots, plus C_{t−1}.
  - A new pair needs ℓ ≤ τ_in; a retained pair needs ℓ ≤ τ_out.
  - Pairs are grouped by their two regions and taken round robin, closest first, up to the budget.
  - α = clip((τ_out − ℓ)/(τ_out − τ_in), 0.1, 1), normalised.
- **Context set.**
  - Centres are slots of either person that are not contact endpoints and lie within r_n of the other person. The
    closest are kept, up to one budget shared by both people.
  - N(i) is the nearest slot on the other person plus its one-ring in the correspondence graph, limited to the ≤ K
    closest within r_n.
  - The ω are Gaussian weights (σ_n); β = exp(−ℓ² / 2r_n²), normalised over both people.
- **Stance foot.** A source foot supports when its foot joint is < 8 cm above that person's lowest foot-joint height
  and moves slower than 0.25 m/s. At support onset, robot foot points are recorded as anchors and held while support
  lasts.
- **SQP (Eq. 20).** Each iteration solves min ½‖e + JΔq‖² + (μ/2)‖Δq‖² + (λ_slack/2)‖ξ‖², with ξ ≥ 0, using Clarabel.
  - Point Jacobians are J_p − [x − p_b]× J_r, and normal Jacobians are −[n]× J_r. The temporal block uses the
    Gauss-Newton identity. `tests/test_jacobians.py` checks every block against finite differences.
  - Constraints are joint limits, the trust region, and speed limits on (q ⊖ q*_{t−1}) + Δq.
  - Every floor or collision row within the activation distance gets ϕ + J_ϕ Δq ≥ m − ξ.
  - A hard envelope ϕ + J_ϕ Δq ≥ m − 0.9ε protects every row when the iterate is feasible, and otherwise only the rows
    already inside the envelope.
- **Line search.** Steps are q⁺ = q ⊕ ζΔq with ζ = 2^−k. From a feasible iterate (worst violation V ≤ ε), accept if
  V⁺ ≤ ε and f⁺ ≤ f. From an infeasible one, accept if V decreases, or if it is unchanged and f does not increase.
- **Frames** are solved in order, each warm-started from the previous one. Every frame is kept, and
  `diagnostics["valid"]` flags V ≤ ε.

## What is from the paper and what is inferred

### Stated in the paper, used unchanged

| setting | value | where |
|---|---|---|
| slots per person | 4,096 | App. A.1 |
| shared scale | s = H_robot / ((H1 + H2)/2); no per-person re-centring or rescaling | App. A.1, Eq. 8 |
| pose slots | ≤ 12 per non-empty region, sampled without replacement, fixed for the motion; seeds 0 and 1 | App. A.1, Table 4 |
| region pose weights (w_pos, w_nor) | Torso 20/5, Hips 20/0, Head 1/1, Hand and Foot 10/1, Arm, ForeArm, UpLeg and Leg 10/5, Shoulder 0/0.5, UpperArm 0/0.1 | Table 5 |
| objective weights | λ_c 2000, λ_n 100, λ_temp 0.02, λ_foot 50 | Table 4 |
| contact thresholds and budget | τ_in 0.02 m, τ_out 0.03 m, 128 pairs | Table 4 |
| contact selection and α | as above | App. A.2, Eq. 12 |
| context | r_n 0.15 m, σ_n 0.06 m, K 6, 128 centres shared by both people; centres exclude contact endpoints, neighbours do not | Table 4, App. A.2, Eqs. 14-17 |
| temporal term | omitted at the first frame | App. A.2 |
| stance foot | < 8 cm above the lowest foot-joint height over the clip, < 0.25 m/s; up to 8 robot foot points as anchors | App. A.2 |
| SQP | damped Gauss-Newton, μ 0.01, slack penalty 10⁴, Clarabel | App. A.2, Eq. 20, Table 4 |
| trust region | 0.12 m or rad per coordinate | Table 4 |
| speed limits | joints 8 rad/s, root angular 4 rad/s, root linear 2 m/s; omitted at the first frame | Table 4, App. A.2 |
| geometric rows | activation 0.04 m (floor and collision); margins −2 mm (floor) and −3 mm (collision); ≤ 128 floor rows per robot | Table 4, App. A.2 |
| tolerances | acceptance ε 5 mm, envelope 0.9ε | App. A.2 |
| self-collision | skip same-robot body pairs within 3 tree edges | App. A.2 |
| line search | ζ = 2^−k, k = 0..6; acceptance rule as above | Table 4, App. A.2 |
| iterations and stopping | 30 on the first frame, 8 afterwards; stop when the QP fails, ‖Δq‖∞ < 10⁻⁶, or no step is accepted | Table 4, Alg. 1 |
| validity | worst margin violation and componentwise speed excess against the same tolerance; invalid frames are kept | App. A.2 |
| source fingers | finger articulation neutralised | App. A.1 |
| metrics | τ_c 2 cm, τ_n 15 cm, normaliser s_body 1.32 m, MPD from MuJoCo collision geometry, C-F1 micro-averaged over region pairs | App. C.3 |

### Not stated in the paper: our inferences

| setting | our choice | what the paper says |
|---|---|---|
| region assignment | Each vertex goes to its dominant SMPL-X skinning joint. UpperArm is the proximal 30% of the shoulder-elbow bone and Arm the rest. Neck, jaw and eyes count as Head, and eyeball faces are not sampled. | 19 regions, named in Table 5; no assignment rule |
| pose slot draw | drawn once with `numpy.random.default_rng(0)` and `(1)` and stored in the packaged table, so the slots differ from the authors' | seeds 0 and 1; random generator not stated |
| target normals | n̂ = F_t F_0ᵀ R_z(90)ᵀ n_r0: the canonical robot normal, rotated by the slot's source triangle from the canonical mesh to frame t | "calibrating canonical robot normals and transporting them with the source surface deformation, following UMR" |
| foot anchors | the 8 sole slots of the robot foot | "up to eight robot foot-surface points" |
| first frame | pelvis xy from the source; height lifted by 0.793 m minus the person's standing pelvis height; heading from the SMPL-X forward axis; joints at the G1 zero pose (elbows at 90°) | "source-derived root positions and headings with a fixed bent-arm initialization" |
| heights | H = height of the person's canonical SMPL-X mesh (their betas); H_robot = 1.3228 m, the G1 in the correspondence pose | "canonical mesh height"; "the robot height used by the correspondence pipeline" |
| source floor | 2nd percentile of the per-frame lowest foot vertex, over both people | not stated |
| flat hands | "neutralised fingers" read as the SMPL-X zero hand pose | "neutralizes finger articulation" |
| speed excess | per-frame tangent displacement beyond v_max·Δt, compared with ε = 5 mm | "componentwise speed excess against the same tolerance" (no units) |
| "unchanged violation" | \|V⁺ − V\| ≤ 10⁻⁶ | "within numerical tolerance" |
| conflicting box bounds | set to their midpoint (possible only after an accepted infeasible iterate) | not discussed |
| NGE frames | every second frame, to bound cost | not discussed |

### Deviations: where we differ from what the paper states

None of these tunes behaviour. Deviations 2-6 are forced by something the paper relies on that is not available.
Deviation 1 is not: UMR's code is available but not used.

1. **Correspondence.** The paper uses UMR's learned point-cloud correspondence network. Here the per-slot
   displacement field is optimised directly with UMR's three losses: Chamfer, repulsion, and edge smoothness over the
   template's geodesic graph (UMR, arXiv 2609.02134, Eq. 2). It starts from a skeleton-guided map, with a weak prior
   towards that map.
   - UMR's official code, including the training of that network, is at
     [hanyang9/UMR](https://github.com/hanyang9/UMR) (MIT). It was released in September 2026, before this package.
     Earlier versions of these docs wrongly said it was not released. It is not used here, and the two
     correspondences have not been compared. The release ships no configuration for the G1 with Inspire hands used
     here, though it accepts other robot models.
   - Packaged table: coverage median 2.4 mm in both directions, and 97.3% of slots on an anatomically expected link.
     Every other slot lies within 4.2 cm of the joint between its link and an expected one.
   - Rebuild with `dualretarget build-correspondence` (about 10 min on a CPU). A rebuild reproduces the SMPL-X side
     exactly: the same faces, barycentrics, regions, neighbours, pose sets and foot slots. On the robot side it is not
     bit-identical, because the torch fit differs in the fifth digit. When the packaged table was rebuilt this way,
     97% of the robot points stayed within 1 mm of the packaged ones and 20 of the 4,096 moved by more than 1 cm. Those
     20 are around the pelvis, hips and torso, and 4 slots switched to a neighbouring link. The quality figures above
     were unchanged.
2. **Robot hands.** The paper's robot is the 29-DoF G1, without actuated hands. Here the G1 carries Inspire hands. They
   are held open by default and are not optimised; pass `retarget(hands=...)` to drive them.
3. **Robot surface.** The surface is MuJoCo's collision geometry (mesh convex hulls), exterior parts only. The exception
   is the foot: the collision foot is four small spheres, so the convex hull of the visual foot mesh is used for the
   correspondence and the pose term.
4. **Floor rows.** The paper uses sampled surface heights. Here each collision geom contributes its exact signed
   distance to the floor plane, at most 128 rows per robot.
5. **Self-collision pairs** also skip pairs inside one hand, since the fingers are inputs.
6. **Frame rate.** The paper's sources are 30 Hz, and these are 50 Hz. Speed limits and the temporal term scale with
   Δt, but iterations, the trust region and the contact hysteresis act per frame. SCAR therefore gets about 1.7x more
   iterations per second of motion than in the paper.
