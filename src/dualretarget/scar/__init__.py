"""SCAR, surface contact-aware retargeting (OmniInteract, arXiv 2610.26043). Unofficial reproduction."""
from .config import SCARConfig
from .correspondence import SurfaceCorrespondence
from .gpu import SCARGPU
from .solver import SCAR

__all__ = ["SCAR", "SCARConfig", "SCARGPU", "SurfaceCorrespondence"]
