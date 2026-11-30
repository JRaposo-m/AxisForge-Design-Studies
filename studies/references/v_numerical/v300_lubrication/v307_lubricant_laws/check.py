"""Comparator of v307: AxisForge and SlipPY lubricant laws against r302 and the published rows (README section 6).

Records, one per check: ``id`` (L1 law vs r302, S1 SlipPY vs AxisForge, R1-R7 published rows), the library, the
quantity, measured, reference, ``err`` (relative for L1 and S1, absolute in the printed unit for R*), ``tol`` and the
verdict PASS / MISS / RECORD. A MISS is a finding about AxisForge or SlipPY (an issue), never a change here.
"""
from __future__ import annotations

import math
import re

from axisforge.core.lubricants.properties import pressure_viscosity, thermal, viscosity_pressure, viscosity_tp
from axisforge.core.lubricants.properties.mixtures import seeton_mix
from studies.references.r_analytical.r300_lubrication.r302_lubricant_properties import (
    WALTHER_A_ASTM_D341, WALTHER_A_ISO_TR_14179_2, barus, dowson_higginson, houpert_S0, houpert_Z,
    reduced_pressure, roelands_houpert)

from . import literature
from .construction import JET_II, SEABRA_ALPHA_PER_PA, LawCase, walther_vg320

__all__ = ["check", "P_GRID_PA", "TOL_SAME", "TOL_QUADRATURE"]

P_GRID_PA = (0.0, 0.1e9, 0.5e9, 1.0e9, 2.0e9)   # pressures of the L1 / S1 comparisons [Pa]
TOL_SAME = 1e-12            # [-] max relative difference, same law and constants (L1, S1, R6)
TOL_QUADRATURE = 1e-9       # [-] the same for AxisForge's p_iv (Gauss-Legendre quadrature of Barus)
SOURCE = "v307 README section 6"


def _reference(law: str, p: float) -> float:
    """r302's value of ``law`` at p with the Jet II (or Seabra) constants of ``construction``."""
    eta0, alpha, T0 = JET_II["eta0_Pa_s"], JET_II["alpha_per_Pa"], JET_II["T0_K"]
    if law == "barus":
        return barus(p, eta0_Pa_s=eta0, alpha_per_Pa=alpha)
    if law == "roelands_houpert":
        Z = houpert_Z(alpha_per_Pa=alpha, eta0_Pa_s=eta0)
        return roelands_houpert(p, T0, eta0_Pa_s=eta0, T0_K=T0, Z=Z, S0=1.0)    # T = T0: S0 drops out
    if law == "dowson_higginson":
        return dowson_higginson(p)
    if law == "reduced_pressure":
        return SEABRA_ALPHA_PER_PA * reduced_pressure(p, alpha_per_Pa=SEABRA_ALPHA_PER_PA)
    raise KeyError(law)


def _rel(a: float, b: float) -> float:
    """|a - b| / |b|; at b = 0 (alpha q at p = 0) the absolute difference."""
    return abs(a - b) / abs(b) if b != 0.0 else abs(a - b)


def _half_unit(text: str) -> float:
    """Half a unit of the last printed digit of ``text`` (as r302's tests)."""
    m = re.fullmatch(r"[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?", text.strip())
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2)))


def _printed_tol(f, printed: str, inputs: dict, exact=()) -> float:
    """Half unit of ``printed`` plus the change of f when each printed input moves by half a unit (r302 rule)."""
    x = {k: float(v) for k, v in inputs.items()}
    y = f(**x)
    return _half_unit(printed) + sum(abs(f(**{**x, k: x[k] + _half_unit(v)}) - y)
                                     for k, v in inputs.items() if k not in exact)


def _row(cid, library, name, quantity, measured, reference, err, tol, judged=True, note=""):
    verdict = "RECORD" if (tol is None or not judged) else ("PASS" if err <= tol else "MISS")
    return {"case": "v307", "id": cid, "library": library, "name": name, "quantity": quantity,
            "measured": measured, "reference": reference, "err": err, "tol": math.nan if tol is None else tol,
            "verdict": verdict, "note": note, "source": SOURCE}


def _law_rows(cases: list[LawCase]) -> list[dict]:
    rows = []
    for c in cases:
        errs = [_rel(c.evaluate(p), _reference(c.law, p)) for p in P_GRID_PA]
        tol = TOL_QUADRATURE if c.law == "reduced_pressure" else TOL_SAME
        worst = max(range(len(errs)), key=errs.__getitem__)
        rows.append(_row("L1", c.library, c.name, f"{c.law}: max rel diff over p 0-2 GPa vs r302",
                         c.evaluate(P_GRID_PA[worst]), _reference(c.law, P_GRID_PA[worst]), errs[worst], tol,
                         judged=c.same_constants, note=c.note))
    by_name = {c.name: c for c in cases}
    for sl, af in (("SlipPY barus", "AxisForge Exponential"),
                   ("SlipPY roelands (p_0 = 1/5.1e-9 Pa)", "AxisForge RoelandsHoupert at T0"),
                   ("SlipPY dowson_higginson (rho_0 = 1)", "AxisForge DowsonHigginson (0.59 GPa, 1.34 set)")):
        errs = [_rel(by_name[sl].evaluate(p), by_name[af].evaluate(p)) for p in P_GRID_PA]
        rows.append(_row("S1", "SlipPY vs AxisForge", f"{sl} / {af}", "max rel diff over p 0-2 GPa (SR1a-03, SR1a-31)",
                         max(errs), 0.0, max(errs), TOL_SAME))
    return rows


def _published_rows() -> list[dict]:
    rows = []
    H, jet, turbo = "Houpert1985", "App. 1 Mobil Jet II", "App. 1 Turbo 33"
    # R1: Z (Eq. 11) of Jet II at 323 and 373 K with the printed eta0 law ("0.47 to 0.60")
    jet_eta0 = lambda T: 10.0 ** (2.8844 - 2.2388 * math.log10(T * 1.8 - 459.4))        # noqa: E731 (printed law)
    alpha = literature.value(H, jet, "alpha")
    for T, printed in zip((323.0, 373.0), literature.value(H, jet, "Z (Eq. 11) range 323-373 K").split(" to ")):
        f = lambda alpha_per_Pa: viscosity_pressure.houpert_Z(alpha_per_Pa, jet_eta0(T))  # noqa: E731
        z = f(float(alpha))
        rows.append(_row("R1", "AxisForge", "houpert_Z", f"Jet II Z at {T:.0f} K vs printed", z, float(printed),
                         abs(z - float(printed)), _printed_tol(f, printed, {"alpha_per_Pa": alpha})))
        ref = houpert_Z(alpha_per_Pa=float(alpha), eta0_Pa_s=jet_eta0(T))
        rows.append(_row("L1", "AxisForge", "houpert_Z", f"Jet II Z at {T:.0f} K vs r302", z, ref, abs(z / ref - 1.0),
                         TOL_SAME))
    # R2: S0 (Eq. 12), Jet II and Turbo 33
    for label, case, inputs in (("Jet II", jet, {"beta": literature.value(H, jet, "delta = -ln(eta1/eta2)/2"),
                                                  "T0": "340.4", "eta0": literature.value(H, jet, "eta0 at 340.4 K")}),
                                ("Turbo 33", turbo, {"beta": literature.value(H, turbo, "delta"), "T0": "303",
                                                     "eta0": "0.08"})):
        printed = literature.value(H, case, "S0 (Eq. 12)")
        f = lambda beta, T0, eta0: viscosity_tp.houpert_S0(beta, T0, eta0)                # noqa: E731
        x = {k: float(v) for k, v in inputs.items()}
        s0 = f(**x)
        rows.append(_row("R2", "AxisForge", "houpert_S0", f"{label} S0 vs printed", s0, float(printed),
                         abs(s0 - float(printed)), _printed_tol(f, printed, inputs, exact=("T0",))))
        ref = houpert_S0(beta_per_K=x["beta"], T0_K=x["T0"], eta0_Pa_s=x["eta0"])
        rows.append(_row("L1", "AxisForge", "houpert_S0", f"{label} S0 vs r302", s0, ref, abs(s0 / ref - 1.0), TOL_SAME))
    # R3: Turbo 33 Z, RECORD (F-LU-03)
    z = viscosity_pressure.houpert_Z(float(literature.value(H, turbo, "alpha")), 0.08)
    printed = float(literature.value(H, turbo, "Z (Eq. 11)"))
    rows.append(_row("R3", "AxisForge", "houpert_Z", "Turbo 33 Z vs printed 0.567 (F-LU-03)", z, printed,
                     abs(z - printed), None, note="Eq. 11 gives 0.601; p. 242 says 0.6"))
    # R4: p_iv of Barus vs Seabra Tabela 2.3 (alpha q, 6th digit)
    expo = viscosity_pressure.Exponential(alpha=SEABRA_ALPHA_PER_PA)
    for r in literature.rows("SeabraCamposSottomayor2002"):
        p = float(re.search(r"p=([\d.]+) GPa", r["quantity"]).group(1)) * 1e9
        printed = r["value"].split()[0]
        aq = SEABRA_ALPHA_PER_PA * float(pressure_viscosity.p_iv(expo, p, 1.0))
        rows.append(_row("R4", "AxisForge", "p_iv (Exponential)", f"alpha q at {p / 1e9:.2f} GPa vs printed", aq,
                         float(printed), abs(aq - float(printed)), _half_unit(printed)))
    # R5: Walther nu(60 degC) of the ISO/TR 14179-2 VG 320 oil
    printed = literature.value("ISO_TR_14179-2_2001", "ISO/TR 14179-2 sec. 8",
                               "estimated oil temperature; operating viscosity (Ubbelohde-Walter)").split(";")[1].strip()
    for a, judged, note in ((WALTHER_A_ISO_TR_14179_2, True, "a = 0.8 mm2/s (ISO/TR 14179-2, DIN 51563)"),
                            (WALTHER_A_ASTM_D341, False, "a = 0.7 mm2/s, AxisForge default (ASTM D341): another "
                                                         "published convention, not an error")):
        nu = float(walther_vg320(a)(333.15)) * 1e6
        rows.append(_row("R5", "AxisForge", "Walther.from_two_points", f"VG 320 nu(60 degC) [mm2/s], {note}", nu,
                         float(printed), abs(nu - float(printed)), _half_unit(printed), judged=judged))
    # R6, R7: the re-hosted AxisForge tables (READY-INHERITED)
    for case in [r["case"] for r in literature.rows("axisforge_inherited_tables") if r["case"].startswith("LarssonAndersson2000 Table 2")
                 and "text" not in r["case"]]:
        k0, c1, c2 = literature.inherited(case)
        k = thermal.ConductivityLarssonAndersson(k0=k0, c1=c1, c2=c2)
        rows.append(_row("R6", "AxisForge", "ConductivityLarssonAndersson", f"{case}: k(295 K, 0) vs lambda0",
                         float(k(295.0, 0.0)), k0, abs(float(k(295.0, 0.0)) / k0 - 1.0), TOL_SAME))
        ratio = float(k(295.0, 1e9)) / k0
        rows.append(_row("R7", "AxisForge", "ConductivityLarssonAndersson", f"{case}: k(1 GPa)/k0 vs 'about 2'",
                         ratio, 2.0, abs(ratio - 2.0), None))
    for case in ("LarssonAndersson2000 Table 3 paraffinic", "LarssonAndersson2000 Table 3 PAO"):
        rc0, k1, k2, b0, b1, b2 = literature.inherited(case)
        r = thermal.RhoCpLarssonAndersson(rho_cp0=rc0, k1=k1, k2=k2, beta0=b0, b1=b1, b2=b2)
        rows.append(_row("R6", "AxisForge", "RhoCpLarssonAndersson", f"{case}: rho cp(295 K, 0) vs (rho cp)0",
                         float(r(295.0, 0.0)), rc0, abs(float(r(295.0, 0.0)) / rc0 - 1.0), TOL_SAME))
    A, B = literature.inherited("Seeton2006 Table 2 K3A")
    for T in (313.15, 373.15):
        nu = float(seeton_mix(T, A=(A,), B=(B,), w=(1.0,)).x) * 1e6
        rows.append(_row("R7", "AxisForge", "seeton_mix", f"Seeton K3A nu({T - 273.15:.0f} degC) [mm2/s]", nu,
                         math.nan, math.nan, None, note="no viscosity printed with the coefficients"))
    w, A3, B3 = (literature.inherited("Seeton2006 Table 4 HFC407C components")[i:i + 3] for i in (0, 3, 6))
    Am, Bm = literature.inherited("Seeton2006 Table 4 HFC407C (mixed)")
    rule, fit = (float(seeton_mix(250.0, A=a, B=b, w=ww).x) for a, b, ww in ((A3, B3, w), ((Am,), (Bm,), (1.0,))))
    rows.append(_row("R7", "AxisForge", "seeton_mix", "HFC407C mixing rule vs printed mixture fit, nu(250 K) ratio",
                     rule / fit, 1.0, abs(rule / fit - 1.0), None, note="Table 4 'mixed' is a fit of mixture data"))
    return rows


def check(cases: list[LawCase]) -> list[dict]:
    """Every check of v307: the laws of ``cases`` vs r302 (L1), SlipPY vs AxisForge (S1), the published rows (R*)."""
    return _law_rows(cases) + _published_rows()
