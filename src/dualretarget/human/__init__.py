"""Human motion sources: Inter-X recordings and the SMPL-X body model."""
from .interx import InterXPair, inspire_actuation, measured_hands_50hz
from .smplx import SMPLXBody

__all__ = ["InterXPair", "SMPLXBody", "inspire_actuation", "measured_hands_50hz"]
