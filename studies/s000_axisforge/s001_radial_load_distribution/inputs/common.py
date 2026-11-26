"""What every family of s001 shares: material and the modulus of the load group Lambda."""
from __future__ import annotations

from axisforge.core.machine_elements.bearings import ContactAnalysis

E_MPA, NU = 210_000.0, 0.3                                   # steel, rolling element and both raceways
STEEL = dict(contact=ContactAnalysis.ISO16281, e1=E_MPA, e2=E_MPA, nu1=NU, nu2=NU)
# E' = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2) [MPa]; Lambda = F_r / (Z E' Dw^2) (load group, README)
E_PRIME = 1.0 / (2.0 * (1.0 - NU**2) / E_MPA)
S_UM = tuple(10 * k for k in range(13))                     # uniform clearance grid of N0 [um], 0..120
