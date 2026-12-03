"""v302 smooth ellipse: SlipPY's elliptical EHL film (through studies.methods.l300_lubrication) against Nijenbanning et al. 1994 (README)."""
from . import literature
from .check import check
from .construction import CASES, KwehCase, printed_scales, system

__all__ = ["check", "literature", "CASES", "KwehCase", "system", "printed_scales"]
