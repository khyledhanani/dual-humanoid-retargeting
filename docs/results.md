# Results

> [!NOTE]
> These numbers were computed with version 0.1.0, which posed every person with the neutral SMPL-X model. Inter-X
> fits are gendered, and since 0.2.0 each person is posed with the model of their recorded gender. On Inter-X this
> moves a person's height by more than 10 cm for about a quarter of the people. On the benchmark windows it changes
> the contact state of about 17% of the source's hand contacts at the 2 cm threshold. The benchmark has not yet been
> re-run with the gendered models.

## Protocol

- **Windows.** 24 Inter-X windows in [benchmarks/interx_contact24.json](../benchmarks/interx_contact24.json): 20
  contact windows (10 hug, 6 pat on back, 4 support with hand) and 4 handshakes.
- **Solving.** Each recording is solved from frame 0 to the end of its window (whole-motion processing, as in
  OmniInteract), and only the window is scored. `examples/benchmark.py` runs this protocol.
- **Metrics** (`dualretarget.metrics`, OmniInteract App. C.3), on the 4,096 corresponded surface slots of each
  person and robot:
  - **CIE:** mean deviation of the robot contact vector from the source contact vector, over source pairs < 2 cm.
  - **NGE:** the same deviation over the other pairs within 15 cm, on every second frame.
  - Both are in % of 1.32 m and averaged over windows.
  - **C-F1:** F1 of the set of (region, region) pairs in contact, pooled over windows.
  - **MPD:** the deepest robot-robot penetration of each window, averaged over windows; medians are also given.
- **Source.** The SMPL-X motion at the scale the method used: s for SCAR, s_uni for Rhythm. Unless noted, it keeps the
  people's measured fingers. "Flat-hand source" zeroes the finger pose: our reading of the paper's "neutralized
  finger articulation" for SCAR.

## Contact windows (n = 20)

| | CIE ↓ | NGE ↓ | C-F1 ↑ | MPD mean / median (mm) | valid frames |
|---|---|---|---|---|---|
| SCAR, paper (Inter-X, their robot) | 3.98 | 4.99 | 64.08 | 12.0 / – | – |
| SCAR, flat-hand source | 4.53 | 5.52 | 64.3 | 7.7 / 7.7 | 100% |
| SCAR, measured-finger source | 4.76 | 5.63 | 63.3 | 7.7 / 7.7 | 100% |
| Rhythm, literal | 6.36 | 6.16 | 55.6 | 9.4 / 8.4 | 95% |
| Rhythm, corrected (default) | 6.35 | 6.14 | 55.8 | 1.0 / 1.0 | 100% |

On the handshake windows (n = 4), C-F1 is 70.7 for SCAR and 82.8 for literal Rhythm.
- SCAR holds the Inspire hands open, so it cannot reproduce a grip. The paper's G1 has no actuated hands; holding
  them open is our stand-in.
- Literal Rhythm drives the robots with the measured fingers.

## Reading the numbers

- **SCAR** comes close to the paper's Inter-X numbers. It is not a like-for-like replication: the robot (Inspire
  hands), the frame rate (50 vs 30 Hz), the correspondence (see docs/scar.md) and the evaluated motions (20 windows,
  against the paper's own set) all differ.
  - C-F1 matches (64.3 vs 64.08).
  - CIE and NGE are about 0.5 points higher.
  - MPD is lower (7.7 vs 12.0 mm). The paper reports MPD in cm, as the mean over sequences of each sequence's maximum.
  - SCAR's bounds allow 8 mm of penetration: a −3 mm collision margin plus a 5 mm acceptance tolerance. The contact
    term pulls the robots to that bound.
- **Rhythm** has no published CIE, NGE or C-F1. Its paper reports IPR, MPD and an F1 on its own robot and metrics,
  so these rows have no paper counterpart.
- **Uncertainty.**
  - The sample is small: 20 windows from one dataset.
  - No repeated runs. Frame-by-frame local optimisation is sensitive to floating-point differences on hard
    windows: re-solving one support window on a second machine diverged after about 20-35 frames and ended in a
    different motion. So per-window numbers on hard windows are one sample.
  - Gaps much larger than that, such as SCAR's against Rhythm's C-F1, are unlikely to flip, but this was not tested
    with perturbed re-runs.

## Provenance

These numbers come from the research code this package was extracted from.
- The package reproduces that code bit for bit on the same machine and software, with identical `qpos` on every
  frame:
  - SCAR on two recordings (107 and 182 frames);
  - corrected Rhythm on two (107 and 418 frames);
  - literal Rhythm on one (107 frames, including two finger-yield frames).
- On the window checked (SCAR, G005T002A011R002), `dualretarget evaluate` reproduces the research code's CIE, NGE
  and C-F1 counts exactly.
- The Rhythm rows were computed on a different machine from the SCAR rows (see Uncertainty).

Software used: numpy 2.5, scipy 1.16, mujoco 3.12, clarabel 0.11, torch 2.5.
