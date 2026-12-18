"""Retarget one Inter-X recording with SCAR and Rhythm, save both, print their interaction metrics.

    python examples/quickstart.py --data ~/data/inter-x --smplx ~/models/smplx
"""
import argparse

from dualretarget import SCAR, InterXPair, Rhythm
from dualretarget.metrics import evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="Inter-X root (motions/ and skeletons/)")
ap.add_argument("--smplx", required=True, help="folder with SMPLX_NEUTRAL/MALE/FEMALE.npz")
ap.add_argument("--recording", default="G005T002A011R002")
ap.add_argument("--frames", type=int, default=107)
a = ap.parse_args()

pair = InterXPair.load(a.data, a.recording)
scar = SCAR(smplx_model=a.smplx)
for name, solver in (("scar", scar), ("rhythm", Rhythm())):
    result = solver.retarget(pair, n_frames=a.frames)
    result.save(f"{a.recording}_{name}.npz")
    m = evaluate(result, pair, scar.body)
    print(f"{name:7s} valid {100 * result.valid_fraction:5.1f}%  CIE {m['cie']:.2f}  NGE {m['nge']:.2f}  "
          f"C-F1 {m['c_f1']:.1f}  MPD {m['mpd_mm']:.1f} mm")
