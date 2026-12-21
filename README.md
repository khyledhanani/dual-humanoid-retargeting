# dualretarget

Retarget **two-person interactions** (hugs, handshakes, pats on the back) onto **two Unitree G1 humanoids** with
Inspire hands. The package contains unofficial reproductions of two published methods:

| method | paper | what it preserves |
|---|---|---|
| **SCAR** | *OmniInteract*, arXiv [2610.26043](https://arxiv.org/abs/2610.26043), Sec. 3, App. A, Tables 4-5 | 4,096 corresponded surface points per person: contacts, the near-field geometry around them, and body pose |
| **Rhythm IAMR** | *Rhythm*, Chen et al., arXiv [2603.02856](https://arxiv.org/abs/2603.02856) (v3), Sec. III-A and App. A | an interaction mesh over 21 keypoints per person: per-person Laplacian shape and distance-weighted cross-person edges |

> [!IMPORTANT]
> **This is an unofficial reproduction.** It is not the authors' code, and the authors of OmniInteract and Rhythm did
> not write, review or endorse it. Neither paper has released code, so both methods were rebuilt from the paper text
> alone. Where a paper leaves a setting unstated, the value here is our inference. Every such setting is marked as
> inferred, in the code and in the docs (see [What is from the papers and what is inferred](#what-is-from-the-papers-and-what-is-inferred)).
> Results may differ from the authors' implementations.

Both methods solve each frame as a sequential QP over both robots at once: 2 × (6-DoF base + 29 joints). Robot-robot,
self and floor collisions are linearised constraints. The solver is [Clarabel](https://clarabel.org), and kinematics
and distances come from [MuJoCo](https://mujoco.org).

## Install

```bash
pip install git+https://github.com/khyledhanani/dual-humanoid-retargeting   # Python >= 3.10
```

The robot assets and the SCAR correspondence table are included. For development, clone and install editable:

```bash
git clone https://github.com/khyledhanani/dual-humanoid-retargeting && cd dual-humanoid-retargeting
pip install -e ".[dev]"     # + pytest, ruff
pip install -e ".[build]"   # + trimesh, only for rebuilding the surface correspondence
```

The package is not on PyPI: it reimplements other authors' methods, so it is distributed from this repository only.

## Data you need (not included)

* **Inter-X** ([github.com/liangxuy/Inter-X](https://github.com/liangxuy/Inter-X)), non-commercial licence. Use the
  official layout:
  ```
  <inter-x>/motions/G005T002A011R002/P1.npz, P2.npz      # SMPL-X parameters, 120 Hz   (SCAR, Rhythm)
  <inter-x>/skeletons/G005T002A011R002/P1.npy, P2.npy    # 64-joint skeletons, 120 Hz  (Rhythm, measured fingers)
  ```
* **SMPL-X** `SMPLX_NEUTRAL.npz`, `SMPLX_MALE.npz` and `SMPLX_FEMALE.npz` in one folder, from
  [smpl-x.is.tue.mpg.de](https://smpl-x.is.tue.mpg.de) (registration required; all three are in the v1.1 download).
  SCAR needs them, and so do the metrics. Inter-X fits each person with the model of their recorded gender, so pass
  the folder (or the neutral file in it). With only the neutral file, everyone is posed with it and a warning is
  given: the same shape coefficients then give a different body (on Inter-X, a height more than 10 cm off for about
  a quarter of the people).

## Quick start

```python
from dualretarget import InterXPair, SCAR, Rhythm, RhythmConfig

pair = InterXPair.load("~/data/inter-x", "G005T002A011R002")

scar = SCAR(smplx_model="~/models/smplx")   # folder with SMPLX_NEUTRAL/MALE/FEMALE.npz
result = scar.retarget(pair)                  # whole recording at 50 Hz; n_frames=..., start=... to crop
result.save("G005T002A011R002_scar.npz")

rhythm = Rhythm().retarget(pair)                            # with the three corrections (below)
literal = Rhythm(RhythmConfig.literal()).retarget(pair)     # Rhythm exactly as published

print(result.valid_fraction, result.max_penetration)       # share of frames meeting tolerance, metres
```

Command line:

```bash
dualretarget retarget scar   G005T002A011R002 --data ~/data/inter-x --smplx ~/models/smplx --out results
dualretarget retarget rhythm G005T002A011R002 --data ~/data/inter-x --out results [--literal]
dualretarget evaluate results/*.npz --data ~/data/inter-x --smplx ~/models/smplx
dualretarget view results/G005T002A011R002_scar.npz --loop          # MuJoCo viewer
```

On one CPU core both methods take about 0.1 s per frame, so 25-75 s for a 5-15 s interaction. `--workers N` solves
several recordings at once, one process each. Allow 1-2 GB of RAM per worker.

SCAR also has an [experimental CUDA backend](docs/scar_gpu.md) for batches of recordings. Install the
`gpu` extra with a CUDA-enabled PyTorch build and pass `--device cuda --batch-size 24` to `retarget scar`.
Frames stay sequential within each recording. The CPU solver remains the reference for reproducibility.
[Benchmark 256 distinct clips](examples/benchmark_scar_distinct.py) from raw inputs to saved trajectories
and use `--reference` to check every output field against a previous run.

## Output

`RetargetResult` (`.save()` / `RetargetResult.load()`, one `.npz`), 50 Hz, robot axis = (A, B):

| field | shape | |
|---|---|---|
| `root_pos` | (T, 2, 3) | pelvis position, z-up metres |
| `root_quat_xyzw` | (T, 2, 4) | pelvis orientation |
| `joints` | (T, 2, 29) | body joints, order in `metadata["joint_names"]` (Unitree G1 29-DoF order) |
| `hands` | (T, 2, 12) | Inspire actuation, 6 left then 6 right (`metadata["hand_actuated_names"]`) |
| `qpos` | (T, 120) | exact float64 solver state of the two-robot MuJoCo model (`dualretarget.robot.DualG1`) |
| `min_robot_distance` | (T,) | signed distance between the robots (m, capped at 0.2); negative = penetration |
| `diagnostics` | dict | per-frame solver diagnostics: `valid`, `violation`, `iters`, `stop`, per-term objective values |

The per-robot arrays are float32 copies of `qpos`. Person 1 of the recording drives robot A, and person 2 drives robot B.

## Robot

The robot is the Unitree G1 (29 DoF) with Inspire RH56 DFQ hands, in
[src/dualretarget/robot/assets/g1_inspire](src/dualretarget/robot/assets/g1_inspire) (BSD-3-Clause, Unitree Robotics).
Neither method optimises the fingers; they are inputs to both.
* SCAR holds the Inspire hands open. The paper's G1 has no actuated hands, so this is our closest equivalent.
* Rhythm uses the people's measured fingers by default. The paper does not say, so this is our choice.
* Pass `hands=` (T, 2, 12) to `retarget` to supply your own.

## Methods in one paragraph each

**SCAR** first builds a fixed correspondence: 4,096 points on the SMPL-X surface, each paired with a point on the
G1's exterior collision surface and bound to one link. The packaged table was made with
`dualretarget build-correspondence`.

Each frame then minimises the sum of these terms:
- **pose:** region-weighted slot positions and normals;
- **contact interface:** for slot pairs closer than 2 cm in the source (3 cm to keep a pair), the source offset is preserved;
- **near-field context:** Laplacian coordinates of slots within 15 cm of the other person;
- **temporal** smoothing;
- **stance-foot** anchoring.

The solve is a damped Gauss-Newton SQP with slack-relaxed collision rows and a feasibility-first backtracking line search.

**Rhythm** first scales the 21 keypoints of each person to the robot. Each frame then minimises the change of each
person's interaction-mesh Laplacian, the change of cross-person edge vectors (weighted by e^(-γ d)), the orientation
error of four links, and |q_t − q_{t−1}|². Constraints are joint limits, a trust region, non-penetration and foot stick.

Auditing the literal method turned up three faults. The default `RhythmConfig()` fixes them; `RhythmConfig.literal()`
switches all three off:
1. full SQP steps can land inside the partner, so a line search is added;
2. re-anchoring a stance foot every frame lets it creep, so the anchor is held from contact onset;
3. a measured grip narrower than the G1 link it closes on makes the QP infeasible, so the offending hand is opened
   just enough.

See [docs/rhythm.md](docs/rhythm.md).

## What is from the papers and what is inferred

Both implementations are unofficial. [docs/scar.md](docs/scar.md#what-is-from-the-paper-and-what-is-inferred) and
[docs/rhythm.md](docs/rhythm.md) list every setting with its source. Each field of `SCARConfig` and `RhythmConfig` is
tagged the same way in the code: a place in the paper (such as `Table 4` or `App. A.2`) or `inferred`.

**SCAR.** OmniInteract's appendix is detailed (App. A.2, Tables 4-5, Algorithm 1), so almost every number comes from
the paper. That covers:
- the objective weights, contact and context thresholds, and budgets;
- the SQP, its constraints, margins and tolerances;
- the speed limits, iteration counts and line-search rule;
- the region pose weights.

Inferred:
- how SMPL-X vertices are assigned to the 19 regions;
- the formula for the target normals;
- which robot foot points serve as anchors;
- the details of the first-frame pose;
- the source floor height;
- two numerical tolerances.

Deviations from the paper:
- **Correspondence:** UMR's losses are optimised directly instead of using UMR's learned network. UMR's official code
  ([hanyang9/UMR](https://github.com/hanyang9/UMR), MIT, September 2026) includes that network, but this package does
  not use it, and the two have not been compared. Earlier versions wrongly said it was not released.
- **Hands:** the paper's G1 has no actuated hands, so the Inspire hands are held open.
- **Frame rate:** 50 Hz instead of 30 Hz.

**Rhythm.** The paper states the formulation and the four objective weights (w_self 2.0, w_inter 10.0, w_reg 0.1,
λ_rot 0.1). Everything else is inferred:
- the 21 keypoints;
- how the interaction meshes are built (Delaunay) and weighted;
- the stiffness parameters ω_max and γ;
- the four orientation links;
- the collision and foot-stick tolerances, and how foot contact is detected;
- the trust region size and shape;
- the number of SQP iterations per frame (the paper's Algorithm 1 shows a single QP per frame);
- the hands and the frame rate.

Clarabel replaces the paper's CVXPY/OSQP. The three corrections above are additions of this package.

## Results

The table covers the 20 contact windows (hug, pat on back, support with hand) of the 24 Inter-X windows listed in
[benchmarks/interx_contact24.json](benchmarks/interx_contact24.json). The other 4 are handshakes, reported separately in
[docs/results.md](docs/results.md). Metrics follow OmniInteract App. C.3 and are computed on the 4,096 surface slots,
with CIE and NGE in % of the paper's body scale s_body = 1.32 m. `examples/benchmark.py` reruns the protocol.

| | CIE ↓ | NGE ↓ | C-F1 ↑ | MPD (mean of per-recording max) | valid frames |
|---|---|---|---|---|---|
| SCAR, paper (Inter-X, their robot) | 3.98 | 4.99 | 64.08 | 12.0 mm | – |
| SCAR, this package | 4.53 | 5.52 | 64.3 | 7.7 mm | 100% |
| Rhythm, literal | 6.36 | 6.16 | 55.6 | 9.4 mm | 95% |
| Rhythm, corrected (default) | 6.35 | 6.14 | 55.8 | 1.0 mm | 100% |

Rhythm's paper reports other metrics on its own robot, so its rows have no paper counterpart. The SCAR row is scored
against the flat-hand source (the paper's convention); the Rhythm rows against the measured-finger source.

## Tests

```bash
pytest                                    # model, result I/O and finite-difference checks of every Jacobian
DUALRETARGET_INTERX=~/data/inter-x DUALRETARGET_SMPLX=~/models/smplx pytest tests/test_interx.py
```

## Citing

If you use this code, cite the original papers (BibTeX on their arXiv pages) and the data:

* OmniInteract (SCAR), arXiv [2610.26043](https://arxiv.org/abs/2610.26043)
* Rhythm: Learning Interactive Whole-Body Control for Dual Humanoids, arXiv [2603.02856](https://arxiv.org/abs/2603.02856)
* UMR (the correspondence SCAR builds on), arXiv [2609.02134](https://arxiv.org/abs/2609.02134)
* Inter-X: Towards Versatile Human-Human Interaction Analysis, CVPR 2024
* SMPL-X: Expressive Body Capture: 3D Hands, Face, and Body from a Single Image, CVPR 2019

## Licence

The code is Apache-2.0 ([LICENSE](LICENSE)), and the robot assets are BSD-3-Clause (Unitree Robotics). See
[NOTICE](NOTICE) for the shipped correspondence table and for the data that is not included.
