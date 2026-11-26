"""What every family of s001 shares: material and the modulus of the load group Lambda."""
from __future__ import annotations

from axisforge.core.machine_elements.bearings import ContactAnalysis

E_MPA, NU = 210_000.0, 0.3                                   # steel of the study, rolling element and both raceways
STEEL = dict(contact=ContactAnalysis.ISO16281, e1=E_MPA, e2=E_MPA, nu1=NU, nu2=NU)
# Johnson's contact modulus E* = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2) [MPa] (Johnson 1985, ch. 4), NOT Hamrock's
# E' = 2 E*; Lambda = F_r / (Z E* Dw^2) (load group) and cp_tilde = cp / (E* Dw^0.5) use it (README section 5)
E_STAR = 1.0 / (2.0 * (1.0 - NU**2) / E_MPA)
S_UM = tuple(10 * k for k in range(13))                     # uniform clearance grid of N0 [um], 0..120
