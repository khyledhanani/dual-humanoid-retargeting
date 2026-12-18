import numpy as np

from dualretarget.rhythm.source import ROTATION_LINKS
from dualretarget.robot.model import N_ACTIVE, DualG1, InspireHands


def test_dimensions(robot):
    assert robot.model.nq == 120 and robot.model.nv == 118
    assert len(robot.active) == N_ACTIVE == 70
    assert len(robot.joint_names) == 29
    assert all(len(ids) == 29 for ids in robot.q_ids)
    assert all(len(ids) == 24 for ids in robot.hand_q)


def test_hand_expansion_within_limits():
    hands = InspireHands.load()
    act = np.random.default_rng(0).uniform(-1.0, 3.0, (100, 12))
    q = hands.expand(act)
    assert q.shape == (100, 24) and q.dtype == np.float32
    assert (q >= hands.hand_lower).all() and (q <= hands.hand_upper).all()
    open_q = hands.expand(hands.open_pose)
    assert np.array_equal(open_q, np.clip(open_q, hands.hand_lower, hands.hand_upper))


def test_zero_pose_link_frames_are_world_aligned(robot):
    """Rhythm's SMPL-X -> G1 frame mapping assumes the tracked links are world-aligned in the zero pose."""
    robot.forward(robot.standing_qpos(np.array([[0., 0., 0.793], [2., 0., 0.793]]), np.zeros(2)))
    for prefix in ("", "partner_"):
        for name, _, _ in ROTATION_LINKS:
            R = robot.data.xmat[robot.model.body(prefix + name).id].reshape(3, 3)
            assert np.abs(R - np.eye(3)).max() < 1e-6


def test_separated_robots_have_no_inter_robot_rows(robot):
    from dualretarget.robot.constraints import INTER, ConstraintSettings, GeometricConstraints
    gc = GeometricConstraints(robot, ConstraintSettings(0.04, 0.04, -0.002, -0.003))
    robot.forward(robot.standing_qpos(np.array([[0., 0., 0.793], [3., 0., 0.793]]), np.zeros(2)))
    phi, margin, J, kind = gc.rows()
    assert not (kind == INTER).any()
    assert J.shape == (len(phi), 70)
    assert robot.min_robot_distance() == 0.2


def test_visual_model_has_same_kinematics():
    a, b = DualG1(), DualG1(visuals=True)
    assert a.model.nq == b.model.nq and np.array_equal(a.active, b.active)
    assert b.model.ngeom > a.model.ngeom
