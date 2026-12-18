"""Two Unitree G1 humanoids with Inspire hands, and the floor / collision constraints both retargeters share."""
from .constraints import ConstraintSettings, GeometricConstraints
from .model import PELVIS_HEIGHT, DualG1, InspireHands

__all__ = ["ConstraintSettings", "DualG1", "GeometricConstraints", "InspireHands", "PELVIS_HEIGHT"]
