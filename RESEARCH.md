# Batched SCAR 2A — exploratory local replication

Baseline 6ade491, the repository implementation of OmniInteract SCAR, with unchanged Clarabel and MuJoCo metrics.
No earlier research log here. Test whether CUDA improves end-to-end wall time over four single-thread workers
while preserving CPU outputs. Local RTX 3060, 12 GiB, gendered Inter-X, default parameters and identical frame
prefixes. No tuning. Compare CPU one worker as a secondary control. Count startup separately where possible.
Before scaling use synthetic states, then a short development prefix. Check signed distances and row derivatives
against mj_geomDistance, including deliberate overlap and vertical shifts. Exact CPU rows isolate collision error
from QP error but cannot demonstrate GPU collision parity. Check 1e-7 manifold and KKT, 1e-5 steps and Jacobians,
1e-6 m source positions, fallback <0.5%, identical mixed batches. Failure of these gates makes further measurements
diagnostic only. Minimum useful speedup 1.2x over four workers, no loss of validity, report all metric changes
separately by group and hand convention. Paired windows are units, report paired differences and bootstrap
intervals if available. The fixed 24 windows are for comparison only, no independent generalization claim.
Largest unknown is Warp collision accuracy on the exact meshes. First collect baseline and test contact geometry.
Evidence in ignored bench/opt2a. No public record claim.
## Development probes
bench/opt2a/{probe,probe2,geo,qp,pilot}.log. With both geom margins set to 4 cm Warp admitted pairs to 8 cm and overflowed broadphase. Half margins and 768 slots per world with both counters checked remove that overflow. Filtering NxN before CCD matched 31/32 row counts, but some witness normals and distances disagree (up to 3 cm). Geometry gate failed. 50 synthetic QPs, 0 fallbacks, worst KKT 1.1e-13 and max step difference 3.95e-6. Five-frame real prefix, slots within 2.66e-7 m, normals differ by 9.81e-5. Proceeding with requested full runs as diagnostics only. CPU4 282.206 s including startup/I/O.
Gap-only CCD (bench/opt2a/probe3.log, geo2.log) avoids shape inflation. With separated normals oriented along the line of centres, all row counts now agree on 32 states, max distance error 9.93e-6 m and max Jacobian error 0.0244. Discarded the unfinished margin run. Freeze gap variant for full diagnostic runs.

## Source and solver checks

The supplied interpreter loads MuJoCo and MuJoCo Warp 3.12.0, Warp 1.17.0 and PyTorch 2.5.1+cu121.
The direct PyTorch cdist path did not finish a 330-frame prefix in 20 seconds. Replaced it with a bounded
height-sorted search before completing any 24-window CUDA trial. See slab.log and parity.log. A 107-frame
contact sequence had identical contact and context indices, support flags and statistics. Largest absolute
slot difference was 1.90e-7 m, normal difference 5.14e-5. Its CPU qpos and all 13 diagnostics matched the
pre-edit baseline exactly. Explicit XML contact pairs also worked (explicit.log, 8743 pairs). Three warm
calls took 20–27 ms vs 13–17 ms for the captured filtered path including row construction (geo2.log).
These probes used different capture settings and shared hardware, so the timing is descriptive only.

The additional 50 robot-geometry QPs in realqp.log had zero fallbacks, max KKT 1.07e-11 and median
step difference 8.04e-8. One exceeded 1e-5, max 3.65e-5. The mixed-length singleton now uses batched
cuBLAS to eliminate a 4.21e-13 rounding discrepancy. Full pytest with staged decompressed Inter-X
skeletons (pytest2.log) has 27 passes and one explicit expected failure for maximum contact Jacobian
error. CLI smoke results are in cli.log. The CPU four-worker and CUDA runs overlap other local work.

## Fixed-window result

Logs cpu1.log, cpu4.log, slab.log and score{cpu,gpu}.log, with per-recording score0.json and score1.json
in the respective output folders. All saved arrays matched between CPU runs. GPU batch 24 took 500.02 s
including preparation vs 282.21 s CPU4 and 965.67 s CPU1. GPU solve alone was 392.20 s. Of 42,427 QPs
none fell back. The timing log also counts 76 warm-up QPs. The speed criterion fails. Both reference hand
conventions retained 100% scored validity, with maximum group F1 change 0.128 pp. See docs/scar_gpu.md
for the paired window comparisons. The requested large-batch runs test throughput on repeated prefixes only.

## Throughput and independent validation

The CPU replay in audit.log found zero failures over 6,330 scored CUDA frames, worst excess 0.00499134 m.
Warm equal-length throughput measured 0.217 clips/s on four CPU workers (warmcpu.log), 0.438 at CUDA
128 and 0.544 at CUDA 256 (throughput.log). Device peaks were 3.78 and 7.37 GiB. No fallbacks. The
iteration totals show replica variation despite short mixed-batch equality. These data demonstrate a
local throughput gain on repeated prefixes only. Keep CPU as default. The next discriminating test is
a trace of the first unequal contact witness or active-set decision between identical worlds alongside
a float64 collision reference. Compare matched-length buckets on distinct recordings before scaling.

Final suite (finalpytest.log) after adding direct bounded-query checks and distinct mixed-length poses
passed 28 tests. One strict expected failure remains for the maximum Jacobian error. CPU imports with both
Warp modules blocked succeeded (no_warp.log). Ruff and git diff --check passed. No change to the evaluator.

## 2026-12-19 — second local engineering pass, exploratory

Question: can the same public 70-variable SCAR objective and stopping rules reach 100× four CPU
workers on the same workload? This is optimization of this implementation of OmniInteract SCAR
(see docs/scar.md, solver.py and config.py), with the existing solver as the correctness reference.
No paper performance or generalization claim. No research-pipeline or evaluation changes. The 24
windows have already been inspected. Use the first two prefixes and synthetic states for development.
Reserve the remaining recorded comparisons for a frozen diagnostic replay. No private test split or
paid compute. Budget one local RTX 3060, one development session, up to four CPU workers for
validation. Keep the original numerical gates, CPU KKT fallback, physics checks and 1.2× minimum
useful wall speedup. The prior geometry/step failures still make timing claims diagnostic. For this
pass also require no new invalid scored frames, no window above 0.005 rad joint RMS or 0.30 mm root
RMS vs CPU, and absolute group F1 changes below 0.2 pp for either reference. Check the unmodified
evaluator and bootstrap whole windows as before. Compare same inputs and settings, include source,
solve, CPU distances and saving in the full timer, and separate warm repeated-prefix throughput.
Repeated worlds are a performance load and do not count as independent samples.

Baseline trace in bench/opt2a/profile2.{py,log} (CUDA events on 10-frame repeated prefixes, timings
include instrumentation and nested ranges). Batch 256 spent 10.10 of 19.74 s between row formation
and bounds/solve, dominated by FP64 dense J'J, and 3.18 s producing residuals/J. QP including KKT
took only 0.365 s. Even a free QP cannot meet the target. Batch 24 showed high launch overhead,
especially backtracking. Identical inputs diverged by up to 1.60e-4 in qpos. Next isolate Warp COM
atomics versus contact ordering, then compare sparse FP64 normal equations to the dense reference on
the same states before replacing any computation. Source preparation is a second independent limit.

bench/opt2a/replica.{py,log} isolates a difference before the QP. Across 64 copies of four saved
states, xpos, xmat, xaxis, xanchor and signed distances agreed exactly. Subtree COM differed by
up to 1.19e-7 m and linear Jacobians by 5.54e-8. The installed MuJoCo Warp smooth.py accumulates
child masses with atomic_add. Compute twists directly from hinge axes, pivots and free-root rotation
instead. This removes that reduction, but cannot fix float32 GJK witness differences.

Direct twists removed the observed Jacobian differences on all four replicated inputs
(replica2.log, axes.log). In normal.py/normal.log, 16-row tiles of ancestor columns gave maximum
absolute errors 2.39e-12 in H, 4.55e-13 in g and 9.10e-13 in costs on a synthetic contact,
context, stance and temporal problem. Captured evaluation plus formation took 11.86 ms per 256
worlds vs the approximately 110 ms dense multiplication alone in the original ten-frame trace.
This is an isolated engineering result, different input states. Next capture independent per-world
backtracking while retaining exact settings, KKT checks and reference distance reporting.

bench/opt2a/packed.log compared all constraint rows with the earlier CUDA backend on the same
32 states. Identical RHS and row counts, maximum derivative difference 2.78e-16. The independent
CUDA graph scheduler reproduced both 64-frame inputs exactly across 128 replicas each, 86,912
QPs, 0 fallback. bench/opt2a/pilot256.log: 8.65 s scheduler, 13.88 s with initialization and CPU
results. Longer trajectories can still branch (the 70-frame run in pilot2.log had an individual
coordinate 0.008 from the CPU). The fixed-window RMS and aggregate gates still apply.
Vectorizing context selection and batching SMPL-X hierarchy evaluation by depth reduced warm prep to
0.747 s per 252 frames in prep.log. On the prior 107-frame source check all discrete contact/context
indices, support and statistics matched (parity2.log). The CPU solver stayed bit-identical.
A sorted bounding sphere lower bound before the original CPU distance call preserved every saved
distance on 15,974 CPU and prior GPU frames. minbench.log 3.04 s CPU trajectories vs 4.79 s
minold.log. A more aggressive signed bound and oriented boxes saved little (minbound.log,
minobb.log). Use the conservative sphere bound and preserve all overlapping candidates.

A bounded 32³ grid replaces the slab search. Clamping outliers can only add candidates. Directed
pairs and retained pairs are unioned and sorted by region, layer and distance. prep2.log: warm
0.46–0.48 s/clip on the two development prefixes, while CPU workers were active. Sorting the
static pose rows by link further reduced the 256-world formation probe from 11.86 to 9.29 ms
(normal2.log), with the same numerical bound. steps3.log: 10 GPU tests passed plus the known
geometry xfail. The scheduler passed independent block crossing, hand inputs, callback parity,
packed rows, dense equations and mixed/replicated worlds. Freeze candidate for all 24 windows,
including a cache for the fixed SMPL-X hierarchy. Compare with the new four-worker run and the
pre-existing saved CPU arrays. Keep timers sequential for the two full runs. Some unit and
development probes ran during the CPU comparison. Use fresh output directories.

## Precision follow-up after the first full pass

Frozen pass 1 failed the trajectory gate. bench/opt2a/full2.log, cpu2.log, equal2.log, audit2.log:
56.572 s CUDA including all stages versus 280.840 s CPU4, with 42,366 GPU QPs and no fallback.
All 20 fields of all CPU recordings matched the older reference. Independent CPU checks accepted
all 6,330 scored GPU frames (worst 4.99192 mm) and detected a deliberate 20 cm root drop.
G019T000A000R000 and G003T003A019R020 exceeded the pre-set RMS limits, with a worst 0.01178 rad
joint and 2.533 mm root RMS. Keep these runs and their scores as negatives regardless of later changes.
Counts of contact/context/anchor and valid flags match on these clips (branches.log). Substantial
differences in stop reasons precede path divergence. Hypothesis: rounding in float32 FK makes
objective comparison unreliable near convergence. Alternative: convex witness selection or QP
differences dominate. Try double FK and slot costs while keeping collision meshes, QP and thresholds
unchanged. Check poses against CPU and re-run the same gates. Failure to reduce the drift rejects
this as a sufficient remedy. All windows now count as development, with no generalization claim.

bench/opt2a/fkcheck.log confirms body transforms and Jacobians within 1.89e-15 on 32 states
without the vertical shift. Warp witnesses are still float32, with a worst distance difference
7.81e-5 m and Jacobian difference 0.0322 on these poses. This does not pass the original
derivative gate. Fixed pass 2 in full3.log and audit3.log took 49.590 s including saving
(1.785 s initialization, 12.416 s source, 34.989 s solver and CPU results), 38,578 QPs, no
fallback. All 6,330 scored frames passed CPU recomputation and the positive control failed as
intended. Worst window RMS 0.0016463 rad joints, 0.241753 mm root, 0.001402 rad root rotation.
Largest individual component differences are 0.05078 rad and 6.19 mm. The two earlier outliers
fell within limits while another window's difference increased. Keep double FK, with its fixed
DualG1 assumptions checked explicitly. This is evidence of sensitivity, not proof of unique
solutions. Group scores and repeated-prefix throughput follow separately.

Warm 256-world diagnostic (through3.log, parallel CPU scoring): 75.465 s, 3.392 clips/s versus
the old 0.544, no fallback in 306,176 QPs and no replica differences in poses or diagnostics.
The repeated-prefix harness hides host memory usage: keeping 256 distinct 252-frame source
surfaces alone would require 11.81 GiB. Retain just each pose subset after preprocessing inside
retarget_batch. Public prepare_batch still returns all slots. Require exact saved-field equality
to the frozen double FK run, and run a separate timer without overlapping scoring.

The compact version took 49.119 s with 12.725 s in preparation and 34.306 s including reference
distance reporting (full4.log). Every saved array and metadata field matched pass 2 exactly.
The unmodified evaluator (score3.log, comparison3.md) found a maximum group C-F1 shift under
0.004 pp and no handshake C-F1 change for either convention. No extra invalid frames. Thus
the operational trajectory and group criteria pass on development windows. The original
Jacobian and isolated Clarabel-step limits remain unresolved. Next probe whether computing
CPU distances for the prior block during the GPU solve helps, using identical poses and distance
queries. Only adopt for a material gain (at least 1.2× over serial) and unchanged outputs.


## Final throughput controls

With no concurrent scoring, through4.log measured 64.3635 s for 256 prepared 252-frame clips
on the RTX 3060. That is 3.9774 clips/s, 18.19x the four-worker result of 8 clips in 36.5805 s
(warmcpu4.log). The two repeated inputs had 128 copies each. All poses and diagnostics matched
within each set of copies. 306,176 QPs, zero fallbacks, 5,758.5 MiB device usage sampled and
2,608 MiB PyTorch reserved. Concurrent CPU scoring materially affects timings. Report both.

Negative control in overlap.py and overlap.log with 128 worlds and 96 frames. Concurrent CPU
distance reporting took 5.568 s through the final distance versus 5.475 s for the full serial
control. The first trial also includes initial graph warm-up and omits final diagnostics.
The serial GPU part alone took 4.746 s. Even hiding the entire remaining 0.729 s would only
yield 1.154x, below the 1.2x criterion here. Keep serial distance reporting. First final suite
in tests4.log passed 33 tests plus the known expected failure. smoke4.log has four valid frames.
Test forced overflow and individual-world fallback separately since neither occurred in the run.


The public command replayed all windows from fresh output in 48.728 s and matched every
saved field (cli_windows.log). Cached timing was rejected (cache_guard.log). The synthetic
contact test already has three natural fallback steps per world. Correct the regression test
to subtract the unaffected world's fallback count as measured by the unmodified control
(tests5.log, recovery.log). No runtime algorithm change.

To check what would make a 100x rate plausible, time isolated graphs on a fixed live SQP
iteration using the two development recordings at their window starts, batch sizes 24 and
256. Compare the collision, packed rows, objective and QP costs under the same input states.
These replays cannot estimate whole-clip throughput, and intentionally exclude CPU reporting.
Use the results to check whether a single stage could plausibly close the remaining gap.


## Verdict and next test

The public CPU replay in check4.log on the separately generated cli_windows outputs passed
all 24 windows, 6,330 scored frames, zero additional invalid poses and zero disagreements with
the GPU validity flags. The largest single-frame root displacement is 7.339 mm as a vector,
not the per-axis maximum of 6.19 mm. Full tests6.log has 35 passed, with one strict expected
failure for the contact derivative. Forced recovery and graph recapture passed. All local
evidence paths above are under bench/opt2a unless stated. Group estimates and paired intervals
are in docs/scar_gpu.md. The research pipeline is unchanged.

phase4.py and phase4.log isolate proposals on the two fixed CPU states immediately before their
scoring windows (starts 65 and 132). Median over three sets of 30 CUDA graph replays, no commit.
In milliseconds per proposal, 24 worlds took 4.348, with 2.086 for FK and collision, 0.728
for the gradient and Hessian and 0.959 for QP plus KKT. At 256 worlds the corresponding times
were 19.200, 4.654, 6.979 and 6.473 ms. Stages replay separately, so their sum need not equal
the full time. Even free QPs at the latter mix give an estimated 1.51x on the proposal. Changing
a single stage is insufficient. The strongest simple control remains four parallel CPU workers
using the reference SCAR configuration. Neither development set is held out.

End-to-end goal missed. Full4 at 49.119 s vs CPU4 at 280.840 s gives 5.72x. Matching 100x
requires 2.808 s for 7,987 frames or 2,844 frames/s. Free solves and free CPU result construction
still leave 14.813 s or about 19x. Free source preparation alone caps this run near 7.72x.
These bounds hold only with the other stages unchanged. The initial 0.1 clips/s estimate
belonged to a different pipeline and supplies no matched denominator here.

Keep the reference CPU default. For a next experiment, freeze the quality gates. Time preparation,
device solve and exact CPU result building separately on distinct equal-length 252-frame inputs
on a high-FP64 device. The first test is whether prepared solves can sustain the target alone.
For comparison to the local warm CPU control that requires 21.87 clips/s. If they can, test
GPU-resident batched SMPL-X and contact/context selection including hysteresis against the
CPU targets. If they cannot, profile normal equations, QP and collision jointly before any
scaling. Retain the strict collision and step tests. A new confirmation needs untouched clips
and a fresh matched CPU comparator on the same host. No such hardware or held-out claim here.


The public warm CPU command repeated at 36.705 s or 0.21796 clips/s (cli_cpu_warm.log)
for the same eight solves. Ruff and git diff --check passed. Timing variability here comes
from repeated engineering runs on one machine. The paired intervals in the report concern
quality across recording windows, not timing uncertainty.

A second positive control (audit_boundary.log) perturbed only the last unscored pose by
20 cm horizontally in memory. The public check detected one new invalid scored frame.
This verifies the left-boundary speed check without modifying either saved trajectory.

## 2026-12-19 — further speed optimization on the desktop, exploratory

This pass optimizes the existing repo reproduction of OmniInteract SCAR (docs/scar.md, config.py,
solver.py) against its own fixed CPU and double-precision CUDA outputs. No published performance
comparison. The active pipeline is out of scope. Local 12 GiB RTX 3060, no cloud resources or
new hardware. The reference is the starting uncommitted CUDA implementation described in
docs/scar_gpu.md, before this pass. Keep the original kinematics, objective, thresholds, iteration
budgets, precision and feasibility checks. Earlier float32 drift and the negative CPU-distance
overlap trial rule those shortcuts out. Preserve the strict known xfail, no regressions on it.
No new full numerical parity claim. Evidence for this pass lives in bench/speed3.

Hypothesis: reusing device data, batching the host work and reducing redundant collision work give
a material wall time improvement without changing results. An alternative is irreducible FP64 and
convex collision work. Isolate stages and check against actual complete timers. Use the familiar 24
mixed windows for development and CPU replay. Run the original and frozen new backend with identical
default settings on 256 distinct Inter-X recordings, first 252 frames each, in one batch. Exclude the
24 from a seed-193 sampled list from the validation split (extend with test only if too few). Do
not tune on the 256 outputs. Report separate startup, preparation, solve and saving in fresh folders,
no scoring during timing, warmed kernel cache. At least 1.2x on the 256 end-to-end time is worthwhile.
Keep a simple local change that saves a measurable stage cost only if full times do not regress
(over 5% slower on either workload). Test individual hypotheses before combining. Require exact saved
CUDA output equality including all poses and diagnostics on both workloads for this pass.
Retain the prior CPU gates and group scores on the 24 if identical. New 256 data test relative
preservation only, no CPU fidelity or generalization claim. Independent units are recordings for
quality and entire batches for timing. Report exact mismatch counts, repeated development timings
and raw large-batch times without estimating run variance from correlated frames. Budget one local
session and two large batch runs plus development pilots. No tuning or test-specific solver knobs.

The deterministic selection in full.py reached 256 entirely from the validation split with
no benchmark overlap (inputs.txt SHA256 86d76255b189cff3860a49c855c86b06caee07f72148a1ddc2431e964d19a548).
Starting code checksums in original.sha. Profile earlier probes in bench/opt2a/prep2.log and
phase4.log. The old source path copies 4,096 points per actor per frame out to host and then
back to CUDA before nearest-neighbour queries. First control removes that round trip, keeps
all source outputs and checks exact equality against the original implementation. For the solver
probe rejected backtracking, normal equations, and idle-world overhead separately.

Baseline 256 raw to saved in base256.log was 164.644 s (3.015 load/init, 87.486 source,
53.223 steps, 16.975 finalization, 2.681 save, remainder solver setup). 335,632 QPs, 148
fallbacks. First source change in oneway.log totals 2.205 to 2.002 s on six 252-frame prefixes,
all nested source fields equal. Misnamed base24.log is this first change's development run,
49.382 s and all 480 saved fields identical to bench/opt2a/compact. The pre-change 24 timings
remain 49.119 and 48.728 s. GPU triangle frames match, but naive matrix products changed
the last bits of normals (normalcheck.log). Reproduced the reference NumPy reduction order
in fma.log. Test that change next without relaxing tolerances.

norm.log matched nested source values on six inputs with device normals, 2.161 to 1.705 s.
Next pipeline two device query blocks while the host handles the prior block. Cull candidates
outside the other surface's expanded bounding box, skip empty sets and partition context before
the stable sort. Retain equal-distance ties and original ordering, test against the old source.

The pipelined bounded query and host selection changes in pipe.log cut total source time for
the six development prefixes to 1.255 s vs 2.111 s for the starting implementation in the same
process. All fields match. Three source tests passed. Next isolate graph scheduling using the
same prepared 96-frame windows, first at 24 and then 256 worlds. Compare longer time blocks
to the existing 32, then test deferring collision work for feasible trials that already failed
the cost check. Stopping and line search decisions must be unchanged. Use saved baseline arrays.

control.log and early.log time the actual scheduler, excluding result reporting, on 24
development windows of 96 frames starting at the scored window. The 256 load cycles over the
same inputs. Larger blocks bought 4% at 24 (6.196 to 5.947 s) and under 1% at 256, with extra
memory. Keep 32. Late 256 and early startup may overlap. Evaluating cost before collision
required the same graph replays and QPs with identical poses and diagnostics, taking 5.978
and 17.282 s vs 6.196 and 20.135 s (24 and 256 respectively). Keep this exact rejection rule.
Next test omitting the explicit +/- identity and second copy of J from the QP, including
KKT verification, on the same controls. Check near-singular and inconsistent cases separately.

The compact QP reduced the same scheduler probe further to 5.785 and 15.808 s with
identical output (compact.log, compact_test.log). Keep it. CPU distance reporting is the
next independent target. distance.log shows 600,267 calls for 7,987 poses on the 24,
mostly mesh against mesh. The previous NumPy OBB pilot improved little. Test batched
projection gaps on GPU using MuJoCo transforms, retaining every box overlap and computing
all actual distances with the original MuJoCo function. Fall back on overflow. Require
identical results even on perturbed poses and material improvement over the old path.

gpudist.log saw 600,267 to 158,709 CPU geometry calls at shortlist width 96, all 7,987
minimum distances identical on mixed recordings, 3.726 s to 1.168 s including instrumentation.
Width 32 cost 2.53 to 2.64 s due to frequent fallback. Prefer 96 and rerun on 2,048 synthetic
poses against the existing path. Include deliberate crowding and separated robots.

gpudist2.log has exact equality at widths 96 and 128 on the saved 24 and width 96 on all
2,048 synthetic poses. Timed 0.960 s at width 96 on the 24. Kept 96. Integrate the screening
only into the CUDA result path. Probe the combined 24 before additional tuning.

combined24.log took 38.488 s including 7.429 s of preparation, 26.527 s in steps and
1.195 s of finalization. All 480 arrays and metadata fields (24 times 20) exactly equal
to compact. preptrace.log identifies 30 ms per prefix for floor estimation and 12 calls
to shape computation per pair. Next try skinning only the foot vertices for the floor and
reusing the two rest shapes. Require exact nested source equality against the original
SMPL-X code, checking full foot tensors before adoption because GEMM dimensions change.

Rejected the foot-only matrix products even though the six floor estimates matched. Foot
positions drifted by up to 2.38e-7 m for some vertices (foot.log, foot_src.log). Try retaining
full pose offsets with the skinning weights subset only. If any vertex differs, keep full LBS.

foot2.log had exact results on six real sequences for the narrower change. However sweeping
all lengths from 1 to 256 found drift for lengths 1-6 (footall.log). Reject the subset
implementation to avoid possible discrepancies at chunk ends. Use full skinning and only
reuse the two per-clip shapes without changing any matrix dimensions.

The rest-only change in rest.log gave exactly equal nested source values. Six prefixes
took 1.223 s vs 2.226 s at the start. Keep full skinning. Correct the no-context return
for an explicitly zero context budget. Freeze the candidate (frozen.sha) before paired
full runs. Use full.py identically for the retained runs with no concurrent GPU work,
then run the independent CPU replay and test suite. Include the earlier warm 256 two-input
workload as a separate performance control.

frozen24.log records 37.625 s, 38,578 QPs and zero fallbacks, with all 480 fields identical.
An additional diagnostic will replay the fixed CUDA output for all 64,512 prefix frames
with CPU violation checks, counting any disagreement separately. This measures absolute
feasibility of the starting solver's outputs on a new workload. It does not establish
agreement with separately optimized CPU trajectories. No retuning using these observations.

Failure, frozen256.log and frozen256/diff.json. 106.102 s, 334,794 QPs and 143 fallbacks.
19 of 256 qpos trajectories diverge immediately on frame 0, one maximum 2.09 rad with
changed validity. Counts of source contacts, contexts, foot anchors and metadata match.
Reject this variant despite the speedup. The 256 recordings are now diagnostic for root
cause and regression checks. Inspect raw source differences first, then substitute the
previous QP and line-search stages on unchanged inputs. The failure justifies an additional
matched run. Reserve 64 new distinct test recordings (same length, seed 294, exclude the
24 and all 256) for a separate paired test after any correction. Same gates. No algorithm
tuning on the observed motions. Keep all failed results and restart the original CPU audit
after correcting versus the previous GPU output.

diagnose_src.log found all source values equal over the first six changed inputs. In
swap.log the earlier QP and step rules also diverged. In probe.log, six calls to the
same original proposal graph on the same 19 inputs varied in only the collision Jacobian
and QP solution. There were 57 exact ties in 873 contacts, notably ankle meshes against
the plane. The parallel collector's arrival order breaks equal-distance ties. Four identical
full first-frame solves also varied, with 453 to 460 QPs. The first 256 comparison remains
a failure. Make a separate correctness change first, taking the reference MuJoCo floor
Jacobian for tied closest points. Replay the same fix on both implementations. Confirm exact
equality of all saved fields on the same 24, 256 and the additional 64 with this common fix.
Require repeatability on affected inputs, and no new invalid frames on the 24. Also audit
the uncorrected 256 alongside the new result and compare the changed inputs with CPU.
The new comparison isolates speed with fixed semantics, and cannot imply that the original
nondeterministic inputs always yield the same poses. Authorize one additional local pair
for this control within this session. Keep the 1.2x speed criterion and absolute CPU checks.

The reference fixture reproduces all original.sha source hashes before applying only the
identical tie handling to gpu_rows and gpu_steps. tieprobe.log and tieold.log give 455 QPs,
37 Clarabel fallbacks and identical first poses on all 19 in five repetitions per version,
max difference zero across versions. Freeze both for separate full runs (corrected.sha,
reference.sha). The independent test list SHA256 is ca64bae1c9e840ae922a1a4da7eb5832a966428de174edbd8198fcc1ad3defdb.
For ambiguity only, use CPU mj_geomDistance and mj_jac for the floor derivative, preserving
Warp distances, cutoffs and all QP checks. Retest the full 24 against original saved arrays
first, then the corrected 256 pair, then test split. Timings exclude unrelated workloads.

corrected24.log took 38.969 s on the mixed benchmark with 38,578 QPs and no fallback.
All 480 saved fields still match the original compact 24 exactly. Thus the unchanged
contact scores and paired intervals apply to these outputs. CPU replay and direct tie
unit test pending. The 256 comparison is in progress.

Before inspecting the corrected large-batch results, plan a secondary CPU control on every
recording whose poses differ from base256, using the same 252 frames and four CPU workers.
Measure joint and root RMS on all frames and at the first pose, count invalid frames and
changes. The selected subset is diagnostic for the tie correction only, with no population
claim. audit_corrected.py separately checks all 256 and 64 and all changed old poses for
constraint and validity discrepancies. Record failures even on unscored prefixes.

reference256.log and corrected256.log, 163.818 to 105.357 s including load/save, 335,213 QPs,
148 fallbacks each and all 5,120 fields equal (corrected256/diff.json). Preparation 86.978
to 48.505 s, scheduler 53.304 to 44.132 s, finalization 17.224 to 6.202 s. The optimization
passes relative to this identical tie handling. Against the uncorrected base256, changes.log
has 43 pose changes, 244 new flagged invalid and 167 recovered. Three recordings drive all
flag changes. The original large run and this correction cannot support unconditional quality
preservation. Retain the frozen performance conclusion only for matched tie behavior. Inspect
these three with CPU first, then all 43. Do not change the method for confirmation in progress.

The three validity changes are entirely in prefixes starting with an invalid pose. The
previous and corrected outputs respectively report 9 and 252, 252 and 85, and 55 and 56
invalid frames. All other changed poses have the same flags. Test whether this reflects
the CPU reference itself or an effect of assigning a double precision MuJoCo row among
single precision Warp normals. CPU comparison includes first pose and full trajectories.

Frozen confirmation on 64 fresh test recordings (confirmbase.log, confirm.log). Elapsed
51.945 vs 37.830 s, 83,909 QPs and 21 fallbacks in each run, all 1,280 fields exactly
equal. This confirms the speed change with the same tie handling only. Independent CPU
solves on the 43 changed recordings are for quality diagnosis, excluding CPU timing.

warm.log, 37.315 s for 256 prepared copies of two prefixes, 6.861 clips/s, 306,176 QPs,
zero fallbacks and all replicas identical. Device sample 5,862.5 MiB, torch 2,712 MiB.
The first CPU comparison and pytest were interrupted before any result was saved. Verified
no relevant processes or CPU outputs before resuming in cpu_resumed.log and tests_resumed.log.
The latter reports 40 passed and the one known strict Jacobian xfail. CPU reoptimization
of the three recordings with changed validity counts returns 252, 85 and 56 invalid
respectively, exactly the corrected GPU counts. G020T005A027R010 remains fully invalid
on both with a large pose discrepancy (0.344 rad joint RMS). Replacing failed outcomes
with hand-selected initializations would not be a speed-only change. Keep this failure
visible. Complete CPU reoptimization and replay before concluding.

The final replay command now supports --recordings for unscored prefixes. Three affected
recordings (replay_three.log) showed zero validity disagreements, with 393 invalid of 756.
The 24 benchmark replay (replay_windows.log) reproduced audit24.log byte for byte, with
zero invalid of 6,330 scored frames. check_controls.log forced an in-memory false accept at
frame zero, caught it exactly, detected the original pose change, then matched all 5,120
fields and dtypes on corrected256 vs reference256. CLI checks run after timing.

All 43 changed recordings reoptimized with CPU (cpu_resumed.log, cpu_changed.json, 329.58 s,
4 workers, some overlap with tests, no timing claim). score_changed.log gives 492 to 81
disagreements with CPU-solved validity flags, including 244 to 0 CPU-invalid / GPU-valid
frames and 248 to 81 CPU-valid / GPU-invalid frames. All 411 status changes agree with CPU.
All remaining differences in flags are in G005T006A035R012. The union above either RMS
threshold shrank from 7 to 4 with no newly failing recordings. Mean joint RMS 0.02792 to
0.01304 rad and mean root component RMS 4.805 to 2.492 mm. Paired bootstrap intervals
on mean changes in docs/scar_gpu.md. Selection by change limits these results to diagnosis.
Keep the tie correction because it eliminates observed randomness and brings the outputs
closer to reference overall, despite 77 more invalid frames vs one original GPU draw.
Hashes of both solver packages still match their frozen manifests and all 344 saved NPZs
match their respective paired controls byte for byte (original 24, corrected 256 + 64).

audit_corrected.log flagged one apparently valid GPU frame as invalid in the CPU replay.
G043T005A023R019 frame 0 has a finite pose, no active geometric rows, no previous pose and
worst_excess = -inf for original, corrected control, and optimized solver. The CPU solver
accepts this sentinel by definition (robot/constraints.py, scar/solver.py). The replay had
incorrectly treated all nonfinite excesses as violations. Use the actual CPU comparison
V <= acceptance_tol in the validator. Continue rejecting nonfinite poses, NaN and +inf.
The solver and all saved data remain frozen. Add a regression test covering the empty set,
exact threshold, the next float above it and both invalid nonfinite values. Repeat the
full check with this corrected validator (audit_reference.py), retaining the first log.

## Verdict of the further speed pass

Final audit_reference.log verifies 80,640 prefix frames against CPU geometry, floor and
speed checks. All reported flags agree, including 1,761 invalid frames in 18 validation
recordings and 298 invalid frames across four test recordings. No QP failure stops.
The separate scored-window CPU replay (final_windows.log) still accepts all 6,330 frames,
with the exact same report as before the empty-set validator correction. finaltests.log
shows 41 passed and the one known strict xfail on contact Jacobians. Ruff, git diff
--check and the frozen source manifests passed.

Adopt this local speed improvement. With the common floor correction, 1.55× on the
distinct 256 and 1.37× on 64 new recordings both clear 1.2× and preserve every output.
The 24 mixed windows are 1.26× faster than the starting GPU code and 7.21× faster than
the prior four-worker CPU time. Prepared repeated inputs reach 6.86 clips/s (31.37×
that CPU control). No 100× result or unconditional CPU parity. Relative to one earlier
stochastic GPU draw, the tie correction still changes 43 outputs, including invalid
counts as documented above. Use CPU for reference solves. The largest remaining costs
on 256 are input preparation (48.50 s) and frame optimization (44.13 s). A separate
follow-up could try preparing the next batch while solving the current batch. Compare
simultaneous and serial execution for multiple distinct batches, measuring memory,
end-to-end time and exact output equality. The earlier unsuccessful overlap test was
for result construction, a different stage. No active pipeline edits or cloud use.
