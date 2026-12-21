"""Two Unitree G1 humanoids with Inspire hands in one MuJoCo model.

Robot A keeps the body names of the MJCF; robot B is a copy whose names carry the prefix ``partner_``. Both retargeters
optimise the same 70 coordinates: for each robot the 6-DoF floating base and the 29 body joints. The 24 finger joints
of each robot are inputs: they follow the 12 actuated Inspire joints through the hand's mimic table.
"""
from __future__ import annotations

import copy
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.distance import cdist

ASSET_DIR = Path(__file__).resolve().parent / "assets" / "g1_inspire"
PARTNER = "partner_"
PELVIS_HEIGHT = 0.793          # m, standing pelvis height of the G1 (its MJCF rest height)
N_BODY_JOINTS = 29
N_ACTIVE = 2 * (6 + N_BODY_JOINTS)
ROBOT_PREFIXES = ("", PARTNER)


@dataclass(frozen=True)
class InspireHands:
    """Mimic table of the Inspire RH56 DFQ hand: 12 actuated joints (6 per hand, left then right) drive 24 joints."""

    joint_names: tuple[str, ...]
    actuated_names: tuple[str, ...]
    mimic_act_idx: np.ndarray
    mimic_scale: np.ndarray
    mimic_offset: np.ndarray
    act_lower: np.ndarray
    act_upper: np.ndarray
    hand_lower: np.ndarray
    hand_upper: np.ndarray

    @classmethod
    def load(cls, path: Path = ASSET_DIR / "inspire_hand.json") -> InspireHands:
        spec = json.loads(Path(path).read_text(encoding="utf-8"))
        f32 = lambda key: np.asarray(spec[key], np.float32)  # noqa: E731
        return cls(tuple(spec["hand_joint_names"]), tuple(spec["actuated_names"]),
                   np.asarray(spec["mimic_act_idx"], np.int32), f32("mimic_scale"), f32("mimic_offset"),
                   f32("act_lower"), f32("act_upper"), f32("hand_lower"), f32("hand_upper"))

    @property
    def open_pose(self) -> np.ndarray:
        """Actuation of fully open hands (every actuated joint at its lower limit), shape (12,)."""
        return self.act_lower.copy()

    def expand(self, act: np.ndarray) -> np.ndarray:
        """(..., 12) actuated angles -> (..., 24) finger joint angles, clipped to the joint limits."""
        q = act[..., self.mimic_act_idx] * self.mimic_scale + self.mimic_offset
        return np.clip(q, self.hand_lower, self.hand_upper).astype(np.float32)


def _is_visual(geom: ET.Element) -> bool:
    return geom.get("group") == "1" or (geom.get("contype") == "0" and geom.get("conaffinity") == "0")


@lru_cache(maxsize=2)
def robot_xml(visuals: bool = False) -> str:
    """MJCF of one G1 + Inspire robot (floor included). Without visuals only collision geometry is kept."""
    root = ET.fromstring((ASSET_DIR / "g1_inspire.xml").read_text(encoding="utf-8"))
    root.find("compiler").set("meshdir", str(ASSET_DIR / "meshes"))
    if not visuals:
        for body in root.iter("body"):
            for geom in list(body.findall("geom")):
                if _is_visual(geom):
                    body.remove(geom)
        used = {g.get("mesh") for g in root.iter("geom")}
        asset = root.find("asset")
        for mesh in list(asset.findall("mesh")):
            if mesh.get("name") not in used:
                asset.remove(mesh)
    return ET.tostring(root, encoding="unicode")


def single_robot_model(visuals: bool = False) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(robot_xml(visuals))


def dual_robot_xml(visuals: bool = False) -> str:
    """MJCF with the robot duplicated as ``partner_*``."""
    tree = ET.fromstring(robot_xml(visuals))
    ET.SubElement(tree, "size", {"memory": "128M"})
    world = tree.find("worldbody")
    partner = copy.deepcopy(world.find("body"))
    for elem in partner.iter():
        if "name" in elem.attrib:
            elem.set("name", PARTNER + elem.get("name"))
    world.append(partner)
    return ET.tostring(tree, encoding="unicode")


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def tpose_joints(joint_names) -> np.ndarray:
    """G1 canonical T-pose: arms horizontal and straight, palms down, thumbs forward (the SMPL-X zero pose)."""
    ix = {n: i for i, n in enumerate(joint_names)}
    j = np.zeros(len(joint_names))
    j[ix["left_shoulder_roll_joint"]] = np.pi / 2
    j[ix["right_shoulder_roll_joint"]] = -np.pi / 2
    j[ix["left_elbow_joint"]] = np.pi / 2
    j[ix["right_elbow_joint"]] = np.pi / 2
    return j


class DualG1:
    """Two-robot MuJoCo model, its index tables and the state operations both retargeters share.

    ``qpos`` is the full MuJoCo configuration (both floating bases, body joints and fingers). Optimisation steps live
    in the 70-dimensional tangent space of the active coordinates (``active`` indexes MuJoCo's velocity vector).
    """

    def __init__(self, visuals: bool = False):
        self.model = mujoco.MjModel.from_xml_string(dual_robot_xml(visuals))
        self.data = mujoco.MjData(self.model)
        self.hands = InspireHands.load()
        spec = json.loads((ASSET_DIR / "inspire_hand.json").read_text(encoding="utf-8"))
        self.joint_names: tuple[str, ...] = tuple(spec["body_joint_names"])
        m = self.model
        root_b = int(m.body(PARTNER + "pelvis").jntadr[0])
        self.partner_q = int(m.jnt_qposadr[root_b])               # qpos address of robot B's floating base
        partner_v = int(m.jnt_dofadr[root_b])
        self.hand_q = [np.array([m.joint(p + n).qposadr[0] for n in self.hands.joint_names]) for p in ROBOT_PREFIXES]
        active = []
        for p, base in zip(ROBOT_PREFIXES, (0, partner_v)):
            active.extend(range(base, base + 6))
            active.extend(int(m.joint(p + n).dofadr[0]) for n in self.joint_names)
        self.active = np.asarray(active)
        assert len(self.active) == N_ACTIVE
        self.q_ids = [np.array([int(m.jnt_qposadr[m.joint(p + n).id]) for n in self.joint_names], dtype=int)
                      for p in ROBOT_PREFIXES]
        joint_ids = [m.joint(n).id for n in self.joint_names]
        self.j_lower = m.jnt_range[joint_ids, 0].copy()
        self.j_upper = m.jnt_range[joint_ids, 1].copy()
        self.joint_cols = [np.arange(6, 35), np.arange(41, 70)]   # body-joint columns of each robot in the tangent
        self.floor_geom = m.geom("floor").id
        labels = [m.body(int(b)).name for b in m.geom_bodyid]
        self.geoms = [np.array([g for g, n in enumerate(labels) if m.geom_bodyid[g] > 0 and not n.startswith(PARTNER)]),
                      np.array([g for g, n in enumerate(labels) if n.startswith(PARTNER)])]
        self._pair_rsum = m.geom_rbound[self.geoms[0]][:, None] + m.geom_rbound[self.geoms[1]][None, :]
        self._fromto = np.zeros(6)

    # ------------------------------------------------------------------ state
    @property
    def nq(self) -> int:
        return self.model.nq

    def forward(self, q: np.ndarray) -> None:
        """Set qpos and update what the retargeters read: body and geom poses, and the quantities mj_jac uses.

        This is the kinematic part of mj_forward (mj_kinematics, mj_comPos), without collision detection and dynamics;
        the poses and Jacobians are the same as after a full mj_forward.
        """
        self.data.qpos[:] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def integrate(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """q (+) dq for a 70-dimensional tangent step."""
        out = q.copy()
        full = np.zeros(self.model.nv)
        full[self.active] = dq
        mujoco.mj_integratePos(self.model, out, full, 1.0)
        return out

    def tangent_diff(self, q_from: np.ndarray, q_to: np.ndarray) -> np.ndarray:
        """q_to (-) q_from restricted to the 70 active coordinates."""
        v = np.zeros(self.model.nv)
        mujoco.mj_differentiatePos(self.model, v, 1.0, q_from, q_to)
        return v[self.active]

    def with_hands(self, q: np.ndarray, act_a: np.ndarray, act_b: np.ndarray) -> np.ndarray:
        """Copy of q with both robots' fingers set from (12,) Inspire actuations."""
        q = q.copy()
        for r, act in enumerate((act_a, act_b)):
            q[self.hand_q[r]] = self.hands.expand(act)
        return q

    def standing_qpos(self, root_pos, yaw) -> np.ndarray:
        """Both robots at the given root positions (2, 3) and headings (2,), all joints zero (elbows bent 90 deg)."""
        q = np.zeros(self.model.nq)
        for base, r in ((0, 0), (self.partner_q, 1)):
            q[base:base + 3] = root_pos[r]
            q[base + 3:base + 7] = yaw_quat_wxyz(yaw[r])
        return q

    def set_rest_pose(self, joints_a, root_a=(0., 0., PELVIS_HEIGHT), joints_b=None, root_b=(5., 0., PELVIS_HEIGHT),
                      hand_act=None) -> None:
        """Write a rest configuration into ``data`` without joint-limit clipping (used for geometry tables)."""
        d = self.data
        d.qpos[:] = 0
        d.qpos[0:3] = root_a
        d.qpos[3] = 1.0
        d.qpos[self.partner_q:self.partner_q + 3] = root_b
        d.qpos[self.partner_q + 3] = 1.0
        d.qpos[self.q_ids[0]] = joints_a
        d.qpos[self.q_ids[1]] = joints_a if joints_b is None else joints_b
        act = self.hands.act_lower if hand_act is None else hand_act
        for r in (0, 1):
            d.qpos[self.hand_q[r]] = self.hands.expand(act)
        mujoco.mj_forward(self.model, d)

    def set_state(self, root_pos_a, root_quat_a_xyzw, joints_a, root_pos_b, root_quat_b_xyzw, joints_b) -> None:
        """Set both bodies from root positions, xyzw root quaternions and joint angles (clipped to the limits).

        Fingers are left as they are in ``data.qpos``.
        """
        d = self.data
        for base, pos, quat, joints, ids in ((0, root_pos_a, root_quat_a_xyzw, joints_a, self.q_ids[0]),
                                             (self.partner_q, root_pos_b, root_quat_b_xyzw, joints_b, self.q_ids[1])):
            d.qpos[base:base + 3] = pos
            d.qpos[base + 3:base + 7] = [quat[3], quat[0], quat[1], quat[2]]
            d.qpos[ids] = np.clip(joints, self.j_lower, self.j_upper)
        mujoco.mj_forward(self.model, d)

    # ------------------------------------------------------------------ geometry
    def min_robot_distance(self) -> float:
        """Minimum signed A-B distance on the original MuJoCo geoms, capped at 0.2 m."""
        p = self.data.geom_xpos
        ga, gb = self.geoms
        # A pair of disjoint bounding spheres provides a lower bound on the gap.
        # Never use a sphere estimate to discard a possible penetration.
        bound = (cdist(p[ga], p[gb]) - self._pair_rsum).ravel()
        first = bound.argmin()
        guard = 1e-9
        if bound[first] > 0.2 + guard:
            return 0.2

        def distance(index):
            a, b = divmod(int(index), len(gb))
            return mujoco.mj_geomDistance(self.model, self.data, int(ga[a]), int(gb[b]), 0.2, self._fromto)

        best = distance(first)
        bound[first] = np.inf
        remaining = np.flatnonzero(bound <= max(best, 0.0) + guard)
        for index in remaining[bound[remaining].argsort()]:
            if bound[index] > max(best, 0.0) + guard:
                break
            best = min(best, distance(index))
        return float(best)
