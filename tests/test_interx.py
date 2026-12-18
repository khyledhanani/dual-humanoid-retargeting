"""End-to-end runs on one Inter-X recording. Skipped unless the data and SMPL-X model are available:

    DUALRETARGET_INTERX=/path/to/inter-x  DUALRETARGET_SMPLX=/path/to/SMPLX_NEUTRAL.npz  pytest tests/test_interx.py
"""
import os

import numpy as np
import pytest

ROOT, SMPLX = os.environ.get("DUALRETARGET_INTERX"), os.environ.get("DUALRETARGET_SMPLX")
RECORDING = os.environ.get("DUALRETARGET_RECORDING", "G005T002A011R002")
pytestmark = pytest.mark.skipif(not ROOT, reason="set DUALRETARGET_INTERX to run on Inter-X data")


@pytest.fixture(scope="module")
def pair():
    from dualretarget import InterXPair
    return InterXPair.load(ROOT, RECORDING)


def test_rhythm(pair):
    from dualretarget import Rhythm
    res = Rhythm().retarget(pair, n_frames=20)
    assert len(res) == 20 and np.isfinite(res.qpos).all()
    assert res.valid_fraction > 0.9


@pytest.mark.skipif(not SMPLX, reason="set DUALRETARGET_SMPLX to run SCAR")
def test_scar_and_metrics(pair):
    from dualretarget import SCAR
    from dualretarget.metrics import evaluate
    scar = SCAR(smplx_model=SMPLX)
    res = scar.retarget(pair, n_frames=20)
    assert len(res) == 20 and res.valid_fraction == 1.0
    row = evaluate(res, pair, scar.body, scar.corr, scar.robot)
    assert row["frames"] == 20 and row["mpd_mm"] >= 0
