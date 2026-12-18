"""Gendered model selection in SMPLXBody, on small synthetic model files (the real SMPL-X files are not needed)."""
import warnings

import numpy as np
import pytest

from dualretarget.human.smplx import SMPLXBody, gender_of

V = 60


def fake_model(path, offset, seed):
    rng = np.random.default_rng(seed)
    weights = np.zeros((V, 55))
    weights[np.arange(V), np.arange(V) % 55] = 1.0
    kintree = np.stack([np.r_[-1, np.arange(54)], np.arange(55)])
    np.savez(path, v_template=rng.normal(size=(V, 3)) + offset, shapedirs=rng.normal(size=(V, 3, 20)) * 0.01,
             posedirs=np.zeros((V, 3, 486)), J_regressor=np.eye(55, V), weights=weights,
             kintree_table=kintree, f=np.array([[0, 1, 2], [1, 2, 3]]))


@pytest.fixture
def folder(tmp_path):
    for i, (g, off) in enumerate((("NEUTRAL", 0.0), ("MALE", 1.0), ("FEMALE", -1.0))):
        fake_model(tmp_path / f"SMPLX_{g}.npz", off, i)
    return tmp_path


def test_gendered_models_are_used(folder):
    betas = np.zeros(10)
    for path in (folder, folder / "SMPLX_NEUTRAL.npz"):         # the folder or the neutral file in it
        body = SMPLXBody(path)
        assert body.genders == ("neutral", "male", "female")
        means = {g: body.canonical(betas, g)[0].mean(0) for g in body.genders}
        assert not np.allclose(means["male"], means["neutral"])
        assert not np.allclose(means["female"], means["male"])


def test_actor_gender_drives_posing(folder):
    body = SMPLXBody(folder)
    T = 2
    actor = dict(betas=np.zeros((1, 10)), root_orient=np.zeros((T, 3)), pose_body=np.zeros((T, 63)),
                 pose_lhand=np.zeros((T, 45)), pose_rhand=np.zeros((T, 45)), trans=np.zeros((T, 3)),
                 gender=np.array("female"))
    v_female, _ = body.posed_window(actor, 0, 1)
    v_neutral, _ = body.posed_window({k: v for k, v in actor.items() if k != "gender"}, 0, 1)
    rest_female = body.canonical(np.zeros(10), "female")[0]
    assert np.allclose(v_female[0], rest_female, atol=1e-5)
    assert not np.allclose(v_female, v_neutral)


def test_missing_gendered_file_falls_back_with_one_warning(folder):
    (folder / "SMPLX_MALE.npz").unlink()
    body = SMPLXBody(folder)
    assert body.genders == ("neutral", "female")
    with pytest.warns(UserWarning, match="SMPLX_MALE.npz not found"):
        v_male, _ = body.canonical(np.zeros(10), "male")
    assert np.allclose(v_male, body.canonical(np.zeros(10))[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        body.canonical(np.zeros(10), "male")                     # warned once only


def test_gender_of():
    assert gender_of({"gender": np.array("Male")}) == "male"
    assert gender_of({}) == "neutral"
    with pytest.raises(ValueError):
        gender_of({"gender": "robot"})
