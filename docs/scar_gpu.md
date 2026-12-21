# Experimental CUDA SCAR

The default solver is the CPU reference. Install CUDA-enabled PyTorch and the GPU extra to run the experimental backend.
The local tests used PyTorch 2.5.1+cu121, MuJoCo 3.12.0, MuJoCo Warp 3.12.0 and Warp 1.17.0.
Warp compiles kernels on first use. A single recording still has a sequential dependency between frames.

```sh
pip install -e ".[gpu]"
dualretarget retarget scar G056T000A000R003 G002T000A000R000 --device cuda --batch-size 256 --data DATA --smplx MODELS
python examples/benchmark.py scar --workers 4 --data DATA --smplx MODELS --out bench/cpu --solve-only
python examples/benchmark.py scar --device cuda --batch-size 24 --data DATA --smplx MODELS --out bench/cuda --solve-only
python examples/check_scar_gpu.py --cpu bench/cpu --cuda bench/cuda
python examples/benchmark_scar_gpu.py --data DATA --smplx MODELS --cpu-workers 4 --frames 252
python examples/benchmark_scar_gpu.py --data DATA --smplx MODELS --batches 256 --frames 252
python examples/benchmark_scar_distinct.py --data DATA --smplx MODELS --out bench/distinct
python examples/check_scar_gpu.py --cuda bench/distinct --recordings benchmarks/interx_prefix256.txt
```

The distinct benchmark solves the first 252 frames of each recording in
[the 256-recording list](../benchmarks/interx_prefix256.txt), starting from raw motion files.
It includes initialization and saving. To compare against a previous run, use a fresh
`--out` and add `--reference bench/distinct`. This compares every saved field and dtype
after the timer and exits with a failure for any change. Supply `--recordings FILE`
for a different list of unique IDs, one per line. To run the separate confirmation batch,
pass `--recordings benchmarks/interx_prefix64.txt`. The final command independently replays the
saved poses using CPU geometry and speed limits. It reports all invalid frames and exits with
an error if a validity flag disagrees. It does not require an independently solved CPU trajectory.

Use fresh output directories. The timed runs reject cached trajectories. The replay uses CPU MuJoCo to
check the saved CUDA poses, including speed across the left boundary of the scored window. The 24-window check also tests
the joint and root position RMS limits below. Rerun the two benchmark commands without `--solve-only`
to score the saved trajectories against measured hands. Keep a copy of each `scores.json` before adding
`--flat-source` for the second evaluation. Keep the solver settings the same throughout.

```python
from dualretarget import InterXPair, SCAR

pairs = [InterXPair.load("DATA", rid) for rid in ("G056T000A000R003", "G002T000A000R000")]
solver = SCAR("MODELS", device="cuda", batch_size=256)
results = solver.retarget_batch(pairs, n_frames=[330, 450])
print(solver.fallback_count, solver.qp_count)
```

`SCARGPU` also supports `prepare_batch` and `solve_batch`. Lengths and starts may be scalars or per-clip sequences.
Hand sequences are optional, each shaped (frames, 2, 12). The batch size limits the number of resident worlds.
Source preparation processes clips in order. After computing contacts and context, `retarget_batch` keeps
only the pose subset of surface positions in host memory. Explicit `prepare_batch` keeps all slots for inspection.
GPU targets are packed up to 32 frames at a time. Lower the batch size if memory is limited.

## Numerical limits

The GPU nearest-neighbour kernel searches adjacent cells in a spatial grid. It evaluates squared distances
in float64. The search skips points outside the other surface's expanded bounding box.
While the host selects contacts for one group of frames, CUDA can query the next. Both skinning
and the initial pelvis calculation reuse the actor's rest shape. Surface normals are transported
on the GPU in double precision. Outlying cells are clamped to the edge of the grid, which may add candidates. Contact retention,
region selection and one-ring weighting run on the host using vectorized operations. SMPL-X pose and skinning arithmetic
uses float32 after the float64 shape and Rodrigues operations, so rounding can change near-tied contacts.

The DualG1 forward kinematics and spatial derivatives use float64. Geometry transforms are converted to
float32 for MuJoCo Warp collision queries on the original meshes and primitive geoms. The CPU pair list
filters the NxN broadphase. A positive detection gap keeps the actual shape supports unchanged. Contact distances
and normals come from Warp's float32 collision kernels. The projected Jacobian uses the contact midpoint because
shifting either witness parallel to the normal leaves its normal velocity unchanged. The active row count and
broadphase candidate count are checked against the shared buffer capacity. A saturated buffer raises an error.

Equal distances at multiple points on the same floor mesh can yield different derivatives.
Warp reports these points in arbitrary order. For a tie at the closest distance the solver
uses CPU MuJoCo to obtain the floor Jacobian at that pose, then recomputes the affected
world's QP before committing the step. Distances and activation thresholds stay unchanged.

The batched float64 QP kernel eliminates the nonnegative slacks in the dual and updates the working set by
rank-one operations. It handles joint and velocity bounds directly and reuses each geometric
row for both the slack and protected constraints. A separate KKT check tests feasibility, stationarity and complementarity. A failed check,
singular working set or iteration limit triggers Clarabel on that world. The fallback solves the QP supplied
by the GPU geometry stage. It cannot correct differences in collision witnesses. Result construction computes
robot distances with CPU MuJoCo. A CUDA pass bounds the separation of geom pairs using their
bounding spheres and boxes. All possible overlaps are retained. If the shortlist is exhausted
before ruling out the remaining pairs, the original CPU search runs on that pose.
All scoring uses the original reference evaluator.

**Known limitation.** Convex contact points and normals can differ from CPU MuJoCo. The maximum contact
Jacobian error exceeds 1e-5 on randomized poses. This strict test remains an expected failure. In an earlier
50-problem check on robot geometry, the largest step discrepancy against Clarabel was 3.65e-5, above the
1e-5 target despite a small KKT residual. Small differences can change later line-search decisions. Use
the CPU solver when reference reproducibility is required.

## Execution model

Each clip still starts at its first frame. At each graph replay, every live world evaluates either a new frame
or one backtracking trial. A world that accepts a trial reuses its pose, geometry and objective for the next
QP. Another world in that batch may be retrying a smaller step. From a feasible pose, a trial
with a higher objective must be rejected, so the solver skips collision detection for it.
An infeasible pose still gets the full violation test. The iteration limits, step sizes and
stopping rules are unchanged. The two graphs separate proposal from state updates so
a row overflow can grow the workspace and retry before committing. A saturated Warp buffer raises an error.

A joint affects points on its descendant links. The CUDA kernels use joint axes and pivots to compute
these derivatives directly. For a point p on a descendant, its velocity is the joint's linear velocity
at the origin plus the cross product of angular velocity and p. Normals have only the angular term.
The solver accumulates the triangular part of the normal equations over tiles of 16 vector residuals.
Pose and foot tiles involve just one actor. Contact and context tiles can involve both. Zero columns are
omitted, and the partial sums are reduced in a fixed order. Temporal rows contribute a diagonal block.
Tests compare this path against the original dense residuals and Jacobians in float64.

## Local development results

All runs used a local RTX 3060 (12 GiB) and Ryzen 7 5700X. Timers include initialization,
input loading, preparation, solving, result construction and saving. The kernels were cached.
Scoring and independent replay are separate. Times are individual wall-clock observations on
a shared desktop. The unit for timing is the full batch. Clips in one batch share the same
clock, so they cannot estimate run-to-run variation.

### Distinct 252-frame recordings

The first batch contains 256 validation recordings. A separate test on 64 recordings used
the frozen implementation. Both lists exclude the 24 development recordings. In each split
we shuffled the sorted recording IDs with Python's `random.Random` (seeds 193 and 294)
and selected distinct recordings with both actors available and at least 604 source frames.
Every solve started at frame zero. There was no contact-window selection.

|Batch|Previous CUDA|Optimized CUDA|Clips/s before → after|Speedup|Matching saved fields|
|---|---:|---:|---:|---:|---:|
|[256 validation](../benchmarks/interx_prefix256.txt)|163.82 s|105.36 s|1.563 → 2.430|1.55×|5,120 / 5,120|
|[64 test](../benchmarks/interx_prefix64.txt)|51.95 s|37.83 s|1.232 → 1.692|1.37×|1,280 / 1,280|

Both sides used the same correction for equal-distance floor contacts. The comparison
isolates the speed changes. The validation batch required 335,213 QPs with 148 Clarabel
fallbacks on each version. The test batch required 83,909 QPs with 21 fallbacks per version.
Peak PyTorch reservation on the larger batch fell from 5.20 to 4.21 GiB. This excludes
some Warp allocations and other programs' memory.

|Stage, 256 recordings|Previous CUDA (s)|Optimized CUDA (s)|
|---|---:|---:|
|Prepare human motion and contact targets|86.98|48.50|
|Solve sequential frames across the batch|53.30|44.13|
|Compute minimum distances and build results|17.22|6.20|
|Initialization, loading, other setup and saving|6.31|6.52|

**Effect of the floor correction.** The first attempt without the correction took 106.10 s
versus 164.64 s, but 19 recordings diverged at the first frame. Replaying the original
solver on identical inputs showed that ties between ankle mesh vertices changed which
point supplied the derivative. We rejected that timing for a quality-preserving comparison.
With the correction, all 19 first poses matched across five repeats on each version.

Relative to one run of the original nondeterministic code, the correction changed poses
on 43 validation clips. It marked 244 additional frames invalid and recovered 167. All
411 changes agreed with independently optimized CPU validity flags on those three recordings.

|Recording|Original GPU invalid|Corrected GPU invalid|CPU invalid|
|---|---:|---:|---:|
|G020T005A027R010|9|252|252|
|G040T005A028R016|252|85|85|
|G014T007A035R000|55|56|56|

The first recording failed every frame on both corrected GPU and CPU, with a joint RMS
difference of 0.344 rad. A matching flag alone does not establish pose quality.

We reran the CPU optimizer for all 43 changed recordings. The number of validity flags
that differed from CPU fell from 492 to 81 across 10,836 frames. The remaining 81 are
all in G005T006A035R012, where both GPU versions produced more invalid frames than CPU.
Seven recordings exceeded either development RMS limit before the correction, and four
did afterwards. All four were already outside at least one limit.

|Error versus an independent CPU solve on these 43 recordings|Before|After|
|---|---:|---:|
|Median per-recording joint RMS (rad)|0.0000121|0.0000111|
|Mean per-recording joint RMS (rad)|0.02792|0.01304|
|Median per-recording root component RMS (mm)|0.00129|0.00127|
|Mean per-recording root component RMS (mm)|4.805|2.492|

Paired 95% bootstrap intervals for the mean change were [−0.03837, −0.00030] rad for
joint RMS and [−5.987, −0.022] mm for root RMS (10,000 draws of whole recordings, seed
406). This subset was selected because the original and corrected outputs differed.
It diagnoses the contact fix and cannot estimate error for arbitrary recordings.

**CPU replay of all saved GPU poses.** The CPU recomputed floor, collision and speed
violations on every one of the 80,640 prefix frames. All validity flags agreed. The
validation batch still had 1,761 invalid frames in 18 recordings. The test batch had
298 invalid frames in four recordings. These include initialization frames and were
kept in both the results and timings. This check evaluates the GPU poses themselves.
Only the selected 43 recordings above had a separate CPU optimization in these batches.

### Mixed-length contact benchmark

The 24 distinct Inter-X recordings use all three gendered SMPL-X files. Each solve starts at
frame zero, giving 7,987 solved frames and 6,330 scored frames. These recordings were used
during development. All 480 fields of the optimized CUDA outputs matched the previous GPU
outputs, including poses, diagnostics, distances and metadata.

|Run|Elapsed (s)|Solved frames/s|GPU QPs|Clarabel fallbacks|
|---|---:|---:|---:|---:|
|CPU, four single-thread workers|280.84|28.44|n/a|n/a|
|Previous CUDA, 24 worlds|49.12|162.60|38,578|0|
|Previous CUDA, repeat via benchmark command|48.73|163.91|38,578|0|
|Optimized CUDA, 24 worlds|38.97|204.96|38,578|0|

The optimized GPU ran 1.26× faster than the previous GPU code and 7.21× faster than four CPU
workers. Short tests and development probes overlapped part of the earlier CPU run. The GPU
spent 1.84 s initializing and loading, 7.90 s preparing inputs, 28.94 s solving and building
results, and 0.30 s saving. The 100× target would allow 2.81 s for all stages. Preparation alone
still exceeds that budget. An earlier variant with float32 kinematics exceeded the pose
tolerances on two windows. This version keeps kinematics in float64.

### Motion quality on the 24 recordings

The development criteria were no additional invalid scored frames, joint RMS at most 0.005 rad
and root position component RMS at most 0.30 mm on each window, and less than 0.2 percentage
points of absolute group contact F1 change for each hand convention. All passed on these recordings.
The stricter isolated numerical limits above are still unresolved.

* CPU replay accepted all 6,330 scored frames. The worst constraint excess, including speed, was
  0.004992 against a 0.005 limit. This excess is measured relative to the configured margins.
  A 20 cm downward perturbation failed the same check. Both solvers marked the same 17 frames
  outside the scored windows invalid.
* Worst window RMS was 0.001646 rad for joints, 0.2418 mm for root position components and
  0.001402 rad for root rotation. The largest single-frame joint difference was 0.05078 rad.
  The largest Euclidean root displacement was 7.34 mm. Over all 7,987 frames, stop reasons
  differed on 730 and iteration counts differed on 1,094.
* Absolute group contact F1 changes were below 0.004 percentage points. Individual window changes
  ranged from -0.0253 to +0.0969 percentage points. The four handshake scores were unchanged.

### Warm throughput on two repeated inputs

Each copy of the first two 252-frame prefixes was solved independently. After warming up, the timer
includes graph capture, solving and CPU result construction. It excludes preparation, compilation,
saving and scoring. The four workers each solved both prepared inputs after a barrier. The slowest
worker determines elapsed time.

|Run|Clips|Time (s)|Clips/s|Relative to CPU|Sampled device GiB|
|---|---:|---:|---:|---:|---:|
|CPU, four workers|8|36.58|0.219|1.00x|n/a|
|Previous CUDA, separate from scoring|256|64.36|3.977|18.19x|5.62|
|Previous CUDA, concurrent CPU scoring|256|75.46|3.392|15.51x|5.62|
|Optimized CUDA, separate from scoring|256|37.31|6.861|31.37x|5.73|

The CPU command repeated at 36.70 s or 0.218 clips/s. Before sparse equations and graph scheduling,
the earlier CUDA path measured 0.544 clips/s on this workload while a CPU control ran concurrently.
Each GPU run in the table used 306,176 QPs and zero fallback solves. All 128 replicas of each input had identical
poses and diagnostics. Peak PyTorch reservation in the latest run was 2.65 GiB. Device usage sampled every 50 ms
includes Warp, desktop and other processes. The warm test measures throughput with prepared inputs
and two workload patterns. It gives no estimate for loading and preparing 256 distinct recordings.

## Aggregate scores

Both outputs use the unmodified reference evaluator. CIE and NGE average recordings, contact F1 pools counts, MPD is the mean of window maxima, and validity is the mean of window valid percentages.

|Group|Source hands|Solver|CIE|NGE|C-F1 (%)|MPD (mm)|Valid (%)|
|---|---|---|---|---|---|---|---|
|Contact (20)|Measured|CPU|4.7599|5.5674|64.1787|7.6175|100.000|
|Contact (20)|Measured|CUDA|4.7598|5.5674|64.1822|7.6171|100.000|
|Handshake (4)|Measured|CPU|7.8067|6.5149|72.2222|6.7445|100.000|
|Handshake (4)|Measured|CUDA|7.8069|6.5146|72.2222|6.7445|100.000|
|Contact (20)|Flat|CPU|4.4050|5.4600|65.5753|7.6175|100.000|
|Contact (20)|Flat|CUDA|4.4049|5.4600|65.5789|7.6171|100.000|
|Handshake (4)|Flat|CPU|3.1008|5.9571|71.7694|6.7445|100.000|
|Handshake (4)|Flat|CUDA|3.1007|5.9568|71.7694|6.7445|100.000|

Paired 95% percentile bootstrap intervals for CUDA minus CPU, 10,000 resamples (seed 406) of whole windows within each group. Four handshake windows give especially uncertain estimates. These intervals describe variability across recordings, excluding run-to-run variability.

|Group|Hands|CIE|NGE|C-F1 (pp)|MPD (mm)|Valid (pp)|
|---|---|---|---|---|---|---|
|Contact (20)|Measured|[-0.00037, 0.00011]|[-0.00017, 0.00035]|[-0.00533, 0.01302]|[-0.00112, 0.00002]|[0.00000, 0.00000]|
|Handshake (4)|Measured|[-0.00000, 0.00048]|[-0.00086, 0.00000]|[0.00000, 0.00000]|[-0.00002, 0.00001]|[0.00000, 0.00000]|
|Contact (20)|Flat|[-0.00043, 0.00009]|[-0.00017, 0.00032]|[-0.00520, 0.01308]|[-0.00112, 0.00002]|[0.00000, 0.00000]|
|Handshake (4)|Flat|[-0.00037, -0.00000]|[-0.00110, 0.00000]|[0.00000, 0.00000]|[-0.00002, 0.00001]|[0.00000, 0.00000]|

## Window differences

Differences use the saved float64 qpos on the scored frames only. MuJoCo tangent differences handle quaternion signs. RMS and median absolute difference pool scalar components over time and both actors. Fingers are excluded.

|Recording|Joint RMS (rad)|Joint median (rad)|Root RMS (mm)|Root median (mm)|Rotation RMS (rad)|Rotation median (rad)|CUDA valid (%)|
|---|---|---|---|---|---|---|---|
|G056T000A000R003|8.76331e-06|4.05476e-07|0.00130516|5.64927e-05|3.38967e-06|4.06628e-07|100.00|
|G002T000A000R000|0.00111478|1.04563e-05|0.241752|0.00120168|0.000350064|7.29762e-06|100.00|
|G004T003A000R000|4.80249e-06|4.06714e-07|0.000618797|7.16875e-05|1.31781e-06|4.14826e-07|100.00|
|G008T000A000R000|6.85029e-05|2.77626e-06|0.0118697|0.000364174|4.41482e-05|2.42655e-06|100.00|
|G014T000A000R000|1.10794e-05|4.98577e-07|0.00151788|4.94232e-05|3.88044e-06|3.26636e-07|100.00|
|G019T000A000R000|3.66661e-05|1.0219e-06|0.00426899|0.000117369|9.22161e-06|5.82716e-07|100.00|
|G022T000A000R003|0.00027015|7.61274e-06|0.0506106|0.000821068|8.36402e-05|6.43244e-06|100.00|
|G031T000A000R000|5.37525e-05|6.69234e-07|0.0101101|7.03182e-05|2.12166e-05|3.92538e-07|100.00|
|G034T000A000R000|0.000291187|4.71369e-06|0.0622603|0.000426759|0.000386967|3.77824e-06|100.00|
|G038T000A000R000|9.14138e-06|6.83697e-07|0.00116228|7.64788e-05|2.27382e-06|4.31726e-07|100.00|
|G003T002A011R007|1.39374e-05|4.01291e-07|0.00324896|4.87141e-05|3.72514e-06|2.67904e-07|100.00|
|G005T002A011R002|1.3841e-06|2.77779e-07|0.000324784|2.84661e-05|1.38408e-06|2.09062e-07|100.00|
|G019T002A011R009|3.53305e-05|7.89339e-07|0.00440156|0.000168082|1.5198e-05|7.72251e-07|100.00|
|G032T002A011R003|3.60402e-05|1.31645e-06|0.007653|0.000158157|2.53896e-05|1.06866e-06|100.00|
|G037T002A011R005|2.89008e-05|1.79223e-06|0.00651259|0.000304556|1.24905e-05|1.58251e-06|100.00|
|G040T002A011R008|1.42867e-05|4.56857e-07|0.00164553|5.57939e-05|5.29539e-06|3.19484e-07|100.00|
|G003T003A019R020|0.00164621|1.30979e-05|0.150853|0.00193439|0.00140199|1.41763e-05|100.00|
|G014T003A019R024|0.00046789|2.17169e-06|0.0441213|0.000363835|0.000102265|2.46125e-06|100.00|
|G026T003A019R021|5.13596e-05|2.82179e-06|0.00817878|0.000286618|1.76756e-05|3.41865e-06|100.00|
|G036T003A019R020|1.15229e-05|6.83112e-07|0.00188493|7.08276e-05|4.62877e-06|6.53084e-07|100.00|
|G028T000A001R006|3.30468e-06|3.63717e-07|0.000492516|4.61295e-05|2.86754e-06|2.6201e-07|100.00|
|G006T000A001R006|1.24404e-06|2.98911e-07|0.000172511|3.4295e-05|1.13472e-06|1.81774e-07|100.00|
|G018T000A001R005|5.21382e-07|2.15739e-07|7.50354e-05|2.73101e-05|2.81305e-07|1.06287e-07|100.00|
|G038T000A001R007|0.000551551|1.65546e-06|0.0429825|0.00019703|0.000126828|9.59523e-07|100.00|
