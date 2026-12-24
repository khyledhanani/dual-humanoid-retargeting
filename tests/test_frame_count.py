"""Frame counting between 120 Hz recordings and 50 Hz output; needs no dataset."""
import numpy as np
import pytest

from dualretarget.human.interx import InterXPair, frame_count, resample
from dualretarget.rhythm.source import prepare_source


def _pair(n):
    """Two people standing still for n source frames, with ankles, pelvis and hands at different heights."""
    rng = np.random.default_rng(0)
    skeleton = np.repeat(rng.uniform(0.1, 1.5, (1, 64, 3)), n, 0)
    person = dict(root_orient=np.zeros((n, 3)), pose_body=np.zeros((n, 21, 3)), trans=np.zeros((n, 3)))
    return InterXPair("G000T000A000R000", (person, person), (skeleton, skeleton))


def test_frame_count_is_exact():
    n = np.arange(1, 30001)
    assert [frame_count(int(k)) for k in n] == ((n - 1) * 5 // 12 + 1).tolist()       # 50 / 120 = 5 / 12


# 445 and 829 were refused by Rhythm, 277 lost its last frame in both methods; 446 does not end on a 50 Hz frame.
@pytest.mark.parametrize("n, frames", [(277, 116), (445, 186), (446, 186), (829, 346)])
def test_whole_recording(n, frames):
    pair = _pair(n)
    assert pair.n_frames == len(pair.body_joints_50hz()[0]) == len(pair.hand_skeleton_50hz()) == frames
    assert len(prepare_source(pair, pair.n_frames)) == frames


def test_last_sample_is_reached():
    x = np.arange(445, dtype=float)[:, None]
    assert resample(x, 1 / 120)[-1, 0] == 444
