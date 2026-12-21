"""Two-person to two-humanoid motion retargeting: unofficial reproductions of SCAR (OmniInteract) and Rhythm IAMR.

    from dualretarget import InterXPair, SCAR, Rhythm

    pair = InterXPair.load("~/data/inter-x", "G005T002A011R002")
    scar = SCAR(smplx_model="~/models/smplx").retarget(pair)
    rhythm = Rhythm().retarget(pair)
    scar.save("G005T002A011R002_scar.npz")
"""
from .human import InterXPair, SMPLXBody
from .result import RetargetResult
from .rhythm import Rhythm, RhythmConfig
from .scar import SCAR, SCARGPU, SCARConfig

__version__ = "0.3.0"
__all__ = ["InterXPair", "RetargetResult", "Rhythm", "RhythmConfig", "SCAR", "SCARConfig", "SCARGPU",
           "SMPLXBody", "__version__"]
