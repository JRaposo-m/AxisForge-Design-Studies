"""The lubricant laws under test, built with the published constants and not evaluated (v306 README section 3).

Each ``LawCase`` holds one law of AxisForge ``core/lubricants`` or SlipPY ``contact.lubricant_models``, ready to be
evaluated by ``check``: the "system" of this v item. Constants are the published ones of the rows in
``literature/published/`` (Houpert 1985 Mobil Jet II, Seabra 2002 Tabela 2.3, ISO/TR 14179-2 VG 320). SI units at
every call; AxisForge's Walther takes m2/s, so the published mm2/s are converted here, in ``walther_vg320`` only.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from axisforge.core.lubricants.base import CST_M2_S
from axisforge.core.lubricants.properties import density, pressure_viscosity, viscosity_pressure, viscosity_temperature
from axisforge.core.lubricants.properties import viscosity_tp
from slippy.contact import lubricant_models

__all__ = ["LawCase", "JET_II", "SEABRA_ALPHA_PER_PA", "P_H_PA", "pressure_laws", "walther_vg320", "build"]

# Houpert 1985 App. 1, Mobil Jet II: eta0 at 340.4 K, alpha, delta (printed, Houpert1985_test_data.csv)
JET_II = {"eta0_Pa_s": 9.80e-3, "T0_K": 340.4, "alpha_per_Pa": 1.32e-8, "beta_per_K": 2.6e-2}
SEABRA_ALPHA_PER_PA = 20.0e-9            # SeabraCamposSottomayor2002 Tabela 2.3
P_H_PA = 1.0e9                           # Hertz pressure of the non-dimensional SlipPY forms (any value; 1 GPa)
DH_SLIPPY_SET = {"K0": 5.9e8 / 0.34, "K0p": 1.0 + 2.0 / 0.34}   # 0.59 GPa / 1.34 written in Bair's K0, K0' form


@dataclass(frozen=True)
class LawCase:
    """One law of a library, built and not evaluated.

    ``law`` names the r302 reference it is judged against (``barus``, ``roelands_houpert``, ``dowson_higginson``,
    ``reduced_pressure``); ``evaluate(p_Pa)`` returns the quantity in the reference's terms (eta [Pa s],
    rho/rho0 [-], alpha q [-]); ``same_constants`` False marks a law written with another published constant set
    (RECORD, not judged); ``note`` says which.
    """

    name: str
    library: str
    law: str
    evaluate: Callable[[float], float]
    same_constants: bool = True
    note: str = ""
    params: dict = field(default_factory=dict)


def _scalar(closure):
    """A SlipPY closure (array in, array out) as a function of one pressure."""
    return lambda p: float(closure(np.array([p]))[0])


def pressure_laws() -> list[LawCase]:
    """The pressure laws (viscosity, density, reduced pressure) of AxisForge and SlipPY with the Jet II constants."""
    eta0, alpha, T0 = JET_II["eta0_Pa_s"], JET_II["alpha_per_Pa"], JET_II["T0_K"]
    Z = viscosity_pressure.houpert_Z(alpha, eta0)                       # AxisForge's Z, also judged on its own
    S0 = viscosity_tp.houpert_S0(JET_II["beta_per_K"], T0, eta0)
    p0_houpert = 1.0 / 5.1e-9                                            # Houpert's pole pressure [Pa]
    expo = viscosity_pressure.Exponential(alpha=alpha)
    roel = viscosity_pressure.Roelands(Z=Z)
    roel_h = viscosity_tp.RoelandsHoupert(mu_R=eta0, T_R=T0, Z=Z, S=S0)
    dh_slippy = density.DowsonHigginson(**DH_SLIPPY_SET)
    dh_universal = density.DowsonHigginson()
    expo_seabra = viscosity_pressure.Exponential(alpha=SEABRA_ALPHA_PER_PA)
    sl_barus = lubricant_models.barus(eta0, alpha)
    sl_nd_barus = lubricant_models.nd_barus(P_H_PA, alpha)
    sl_roel = lubricant_models.roelands(eta0, p0_houpert, Z)
    sl_roel_src = lubricant_models.roelands(eta0, 1.96e8, Z)
    sl_nd_roel = lubricant_models.nd_roelands(eta0, p0_houpert, P_H_PA, Z)
    sl_dh = lubricant_models.dowson_higginson(1.0)
    sl_nd_dh = lubricant_models.nd_dowson_higginson(P_H_PA)
    params = {"eta0_Pa_s": eta0, "alpha_per_Pa": alpha, "T0_K": T0, "Z": Z, "S0": S0}
    return [
        LawCase("AxisForge Exponential", "AxisForge", "barus", lambda p: float(expo(p, eta0)), params=params),
        LawCase("AxisForge RoelandsHoupert at T0", "AxisForge", "roelands_houpert",
                lambda p: float(roel_h(T0, p)), params=params),
        LawCase("AxisForge Roelands (pressure, Bair constants)", "AxisForge", "roelands_houpert",
                lambda p: float(roel(p, eta0)), same_constants=False,
                note="pole 6.31e-5 Pa s, -1.96e8 Pa (Bair Eq. 6.33) vs Houpert 9.67, 5.1e-9 1/Pa", params=params),
        LawCase("AxisForge DowsonHigginson (0.59 GPa, 1.34 set)", "AxisForge", "dowson_higginson",
                lambda p: 1.0 / float(dh_slippy(300.0, p)), params=DH_SLIPPY_SET),
        LawCase("AxisForge DowsonHigginson (universal 1.67 GPa, 6.67)", "AxisForge", "dowson_higginson",
                lambda p: 1.0 / float(dh_universal(300.0, p)), same_constants=False,
                note="classic 0.6/1.7 set vs 0.59/1.34 (about 0.7 % at 1 GPa)"),
        LawCase("AxisForge p_iv of Exponential (Seabra alpha)", "AxisForge", "reduced_pressure",
                lambda p: SEABRA_ALPHA_PER_PA * float(pressure_viscosity.p_iv(expo_seabra, p, 1.0)),
                params={"alpha_per_Pa": SEABRA_ALPHA_PER_PA}),
        LawCase("SlipPY barus", "SlipPY", "barus", _scalar(sl_barus), params=params),
        LawCase("SlipPY nd_barus x eta0", "SlipPY", "barus", lambda p: eta0 * _scalar(sl_nd_barus)(p / P_H_PA),
                params=params),
        LawCase("SlipPY roelands (p_0 = 1/5.1e-9 Pa)", "SlipPY", "roelands_houpert", _scalar(sl_roel), params=params),
        LawCase("SlipPY nd_roelands x eta0 (p_0 = 1/5.1e-9 Pa)", "SlipPY", "roelands_houpert",
                lambda p: eta0 * _scalar(sl_nd_roel)(p / P_H_PA), params=params),
        LawCase("SlipPY roelands (p_0 = 1.96e8 Pa, the source value)", "SlipPY", "roelands_houpert", _scalar(sl_roel_src),
                same_constants=False, note="p_0 1.96e8 Pa vs 1/5.1e-9 = 1.9608e8 Pa", params=params),
        LawCase("SlipPY dowson_higginson (rho_0 = 1)", "SlipPY", "dowson_higginson", _scalar(sl_dh)),
        LawCase("SlipPY nd_dowson_higginson", "SlipPY", "dowson_higginson", lambda p: _scalar(sl_nd_dh)(p / P_H_PA)),
    ]


def walther_vg320(a_mm2_s: float) -> viscosity_temperature.Walther:
    """AxisForge's Walther line of the ISO/TR 14179-2 VG 320 oil (nu40 320, nu100 22 mm2/s) with the constant a."""
    return viscosity_temperature.Walther.from_two_points(313.15, 320.0 * CST_M2_S, 373.15, 22.0 * CST_M2_S,
                                                         a=a_mm2_s * CST_M2_S)


def build() -> list[LawCase]:
    """Every law case of the run (the pressure laws; Walther and the indices are judged on their rows in check)."""
    return pressure_laws()
