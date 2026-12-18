import numpy as np

from dualretarget.result import RetargetResult


def test_save_load_roundtrip(robot, tmp_path):
    rng = np.random.default_rng(0)
    T = 5
    roots = np.array([[0., 0., 0.79], [1., 0., 0.79]])
    Q = np.stack([robot.standing_qpos(roots, rng.uniform(-1, 1, 2)) for _ in range(T)])
    hands = np.tile(robot.hands.open_pose, (T, 1))
    diag = dict(valid=np.ones(T, bool), stop=np.array(["small_step"] * T), violation=rng.normal(size=T))
    res = RetargetResult.from_solution("scar", robot, Q, hands, hands, diag)
    res.metadata.update(recording_id="G000T000A000R000", start=3, scale=0.8)
    path = res.save(tmp_path / "r.npz")
    back = RetargetResult.load(path)
    assert back.method == "scar" and len(back) == T
    for k in ("root_pos", "root_quat_xyzw", "joints", "hands", "qpos", "min_robot_distance"):
        assert np.array_equal(getattr(back, k), getattr(res, k))
    assert all(np.array_equal(back.diagnostics[k], v) for k, v in diag.items())
    assert back.metadata["scale"] == 0.8 and back.metadata["recording_id"] == "G000T000A000R000"
    sub = back.frames(1, 3)
    assert len(sub) == 2 and sub.metadata["start"] == 4
    assert np.allclose(np.linalg.norm(res.root_quat_xyzw, axis=-1), 1, atol=1e-6)
