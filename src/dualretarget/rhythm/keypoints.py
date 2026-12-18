"""The 21 interaction-mesh keypoints per person / robot used by Rhythm.

Fifteen body keypoints (pelvis, chest, head, shoulders, elbows, wrists, hips, knees, ankles) and three per hand
(palm centre, index finger, thumb). Each robot keypoint is a fixed point on a G1 link.
"""
from __future__ import annotations

import mujoco
import numpy as np

from ..robot.model import ROBOT_PREFIXES, DualG1

N_KEYPOINTS = 21
FOOT_KEYPOINTS = (13, 14)          # left and right ankle

# (name, G1 link, offset in the link frame, Inter-X body joint from human.interx.SKELETON_JOINTS)
BODY_KEYPOINTS = (
    ("pelvis", "pelvis", (0.0, 0.0, 0.0), "pelvis"),
    ("chest", "torso_link", (0.0, 0.0, 0.18), "spine3"),
    ("head", "torso_link", (0.0, 0.0, 0.41), "head"),
    ("left_shoulder", "left_shoulder_pitch_link", (0.0, 0.0, 0.0), "left_shoulder"),
    ("right_shoulder", "right_shoulder_pitch_link", (0.0, 0.0, 0.0), "right_shoulder"),
    ("left_elbow", "left_elbow_link", (0.0, 0.0, 0.0), "left_elbow"),
    ("right_elbow", "right_elbow_link", (0.0, 0.0, 0.0), "right_elbow"),
    ("left_wrist", "left_wrist_yaw_link", (0.06, 0.0, 0.0), "left_wrist"),
    ("right_wrist", "right_wrist_yaw_link", (0.06, 0.0, 0.0), "right_wrist"),
    ("left_hip", "left_hip_pitch_link", (0.0, 0.0, 0.0), "left_hip"),
    ("right_hip", "right_hip_pitch_link", (0.0, 0.0, 0.0), "right_hip"),
    ("left_knee", "left_knee_link", (0.0, 0.0, 0.0), "left_knee"),
    ("right_knee", "right_knee_link", (0.0, 0.0, 0.0), "right_knee"),
    ("left_ankle", "left_ankle_roll_link", (0.0, 0.0, -0.025), "left_ankle"),
    ("right_ankle", "right_ankle_roll_link", (0.0, 0.0, -0.025), "right_ankle"),
)
# (name, Inspire link, 64-joint Inter-X skeleton point(s) averaged). The palm offset is calibrated (see below).
HAND_KEYPOINTS = (
    ("left_palm", "L_hand_base_link", (40, 49)),
    ("left_index", "L_index_intermediate", (54,)),
    ("left_thumb", "L_thumb_distal", (59,)),
    ("right_palm", "R_hand_base_link", (16, 25)),
    ("right_index", "R_index_intermediate", (30,)),
    ("right_thumb", "R_thumb_distal", (35,)),
)
KEYPOINT_NAMES = tuple(k[0] for k in BODY_KEYPOINTS + HAND_KEYPOINTS)


class RobotKeypoints:
    """Positions (42, 3) and Jacobians (126, 70) of both robots' keypoints (robot A first) at the current state."""

    def __init__(self, robot: DualG1):
        self.robot = robot
        m = robot.model
        links = [k[1] for k in BODY_KEYPOINTS] + [k[1] for k in HAND_KEYPOINTS]
        self.bodies = [m.body(p + name).id for p in ROBOT_PREFIXES for name in links]
        self.offsets = []
        for _ in ROBOT_PREFIXES:
            self.offsets += [np.asarray(k[2], np.float64) for k in BODY_KEYPOINTS]
            self.offsets += [np.zeros(3) for _ in HAND_KEYPOINTS]
        self._calibrate_palms()
        self._jacp = np.zeros((3, m.nv))

    def _calibrate_palms(self):
        """Palm keypoint: half way from the hand base to the middle-finger root, measured at the model's rest state."""
        m = self.robot.model
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for p in ROBOT_PREFIXES:
            for side in ("L", "R"):
                bid = m.body(p + side + "_hand_base_link").id
                w = d.xpos[bid]
                mid = d.xpos[m.body(p + side + "_middle_proximal").id]
                R = d.xmat[bid].reshape(3, 3)
                for k, kb in enumerate(self.bodies):
                    if kb == bid:
                        self.offsets[k] = R.T @ ((mid - w) * 0.5)

    def __call__(self):
        m, d, active = self.robot.model, self.robot.data, self.robot.active
        n = len(self.bodies)
        pts = np.zeros((n, 3), dtype=np.float64)
        J = np.zeros((3 * n, len(active)), dtype=np.float64)
        for i, (bid, off) in enumerate(zip(self.bodies, self.offsets)):
            R = d.xmat[bid].reshape(3, 3)
            p_w = d.xpos[bid] + R @ off
            pts[i] = p_w
            mujoco.mj_jac(m, d, self._jacp, None, p_w, bid)
            J[3 * i:3 * (i + 1)] = self._jacp[:, active]
        return pts, J
