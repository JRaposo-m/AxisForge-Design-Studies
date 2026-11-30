"""r302 criteria P1-P6 (README section 6): the property laws against the printed worked values in ``published/``.

"Half unit" as in r301: half a unit of the last printed digit plus the change of the result when each printed input
moves by half a unit of its last digit.
"""
import csv
import math
import re
from pathlib import Path

import pytest

from studies.references.r_analytical.r300_lubrication.r302_lubricant_properties import (
    WALTHER_A_ASTM_D341, WALTHER_A_ISO_TR_14179_2, barus, dowson_higginson, houpert_S0, houpert_Z,
    reduced_pressure, roelands_houpert, shear_thinning_factor, walther, walther_from_two_points)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"


def _rows(key):
    with (PUBLISHED / f"{key}_test_data.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def half_unit(text: str) -> float:
    m = re.fullmatch(r"[-+]?(\d*)\.?(\d*)(?:[eE]([-+]?\d+))?", text.strip())
    return 0.5 * 10.0 ** (int(m.group(3) or 0) - len(m.group(2)))


def tolerance(f, printed: str, inputs: dict, exact=()) -> float:
    x = {k: float(v) for k, v in inputs.items()}
    y = f(**x)
    tol = half_unit(printed)
    for k, v in inputs.items():
        if k not in exact and x[k] != 0.0:
            tol += abs(f(**{**x, k: x[k] + half_unit(v)}) - y)
    return tol


def _value(rows, case_start, quantity):
    got = [r["value"] for r in rows if r["case"].startswith(case_start) and r["quantity"] == quantity]
    assert len(got) == 1, (case_start, quantity, got)
    return got[0]


HOUPERT = _rows("Houpert1985")
JET = "App. 1 Mobil Jet II"
TURBO = "App. 1 Turbo 33"


def jet_ii_eta0(T_K: float) -> float:
    """Mobil Jet II viscosity law printed in App. 1 (theta in K): eta0 = 10^(2.8844 - 2.2388 log10(1.8 theta - 459.4))
    [Pa s] (a data fit of the paper, used here only to reproduce its worked numbers)."""
    return 10.0 ** (2.8844 - 2.2388 * math.log10(T_K * 1.8 - 459.4))


# ---- P1, P2: Houpert 1985 App. 1 -------------------------------------------------------------------------------------

@pytest.mark.parametrize("T_K", ["340.4", "342.4"])
def test_P1_jet_ii_eta0(T_K):
    printed = _value(HOUPERT, JET, f"eta0 at {T_K} K")
    assert abs(jet_ii_eta0(float(T_K)) - float(printed)) <= half_unit(printed)


def test_P1_jet_ii_delta():
    """delta = -d ln eta/dT from the two printed viscosities 2 K apart."""
    printed = _value(HOUPERT, JET, "delta = -ln(eta1/eta2)/2")
    inputs = {"e1": _value(HOUPERT, JET, "eta0 at 340.4 K"), "e2": _value(HOUPERT, JET, "eta0 at 342.4 K")}
    f = lambda e1, e2: -math.log(e1 / e2) / -2.0                                    # noqa: E731
    assert abs(f(**{k: float(v) for k, v in inputs.items()}) - float(printed)) <= tolerance(f, printed, inputs)


def test_P1_jet_ii_S0():
    """Eq. (12) with the printed delta 2.6e-2, T0 340.4 K and eta0 9.80e-3 Pa s."""
    printed = _value(HOUPERT, JET, "S0 (Eq. 12)")
    inputs = {"beta_per_K": _value(HOUPERT, JET, "delta = -ln(eta1/eta2)/2"), "T0_K": "340.4",
              "eta0_Pa_s": _value(HOUPERT, JET, "eta0 at 340.4 K")}
    f = lambda **x: houpert_S0(**x)                                                  # noqa: E731
    assert abs(f(**{k: float(v) for k, v in inputs.items()}) - float(printed)) <= tolerance(f, printed, inputs)


@pytest.mark.parametrize("T_K, i", [(323.0, 0), (373.0, 1)])
def test_P1_jet_ii_Z_range(T_K, i):
    """Eq. (11) at the ends of 323-373 K with the printed law of eta0 and alpha 1.32e-8: "0.47 to 0.60"."""
    printed = _value(HOUPERT, JET, "Z (Eq. 11) range 323-373 K").split(" to ")[i]
    alpha = _value(HOUPERT, JET, "alpha")
    f = lambda alpha_per_Pa: houpert_Z(alpha_per_Pa=alpha_per_Pa, eta0_Pa_s=jet_ii_eta0(T_K))   # noqa: E731
    assert abs(f(float(alpha)) - float(printed)) <= tolerance(f, printed, {"alpha_per_Pa": alpha})


def test_P2_turbo33_S0():
    """Eq. (12) at 303 K with eta0 0.08 Pa s (text p. 242) and delta 4.76e-2: printed 1.1."""
    printed = _value(HOUPERT, TURBO, "S0 (Eq. 12)")
    inputs = {"beta_per_K": _value(HOUPERT, TURBO, "delta"), "T0_K": "303", "eta0_Pa_s": "0.08"}
    f = lambda **x: houpert_S0(**x)                                                  # noqa: E731
    assert abs(f(**{k: float(v) for k, v in inputs.items()}) - float(printed)) <= tolerance(f, printed, inputs,
                                                                                             exact=("T0_K",))


def test_P2_record_turbo33_Z(record_property):
    """RECORD (F-LU-03): Eq. (11) with eta0 0.08 Pa s and alpha 2.19e-8 gives 0.601 (p. 242 says "Z = 0.6"); App. 1
    prints 0.567. A finding of the paper, not a criterion."""
    Z = houpert_Z(alpha_per_Pa=float(_value(HOUPERT, TURBO, "alpha")), eta0_Pa_s=0.08)
    record_property("Z_eq11", Z)
    record_property("Z_printed", float(_value(HOUPERT, TURBO, "Z (Eq. 11)")))
    assert Z == pytest.approx(0.601, abs=0.0005)


def test_roelands_houpert_slopes():
    """Eq. (4): at p = 0, T = T0 the slopes of ln eta are alpha (Eq. 11 inverted) and -beta (Eq. 12 inverted)."""
    eta0, T0, alpha, beta = 9.80e-3, 340.4, 1.32e-8, 0.026
    Z, S0 = houpert_Z(alpha_per_Pa=alpha, eta0_Pa_s=eta0), houpert_S0(beta_per_K=beta, T0_K=T0, eta0_Pa_s=eta0)
    f = lambda p, T: math.log(roelands_houpert(p, T, eta0_Pa_s=eta0, T0_K=T0, Z=Z, S0=S0))      # noqa: E731
    assert roelands_houpert(0.0, T0, eta0_Pa_s=eta0, T0_K=T0, Z=Z, S0=S0) == pytest.approx(eta0, rel=1e-15)
    assert (f(1e3, T0) - f(-1e3, T0)) / 2e3 == pytest.approx(alpha, rel=1e-6)
    assert (f(0.0, T0 + 1e-4) - f(0.0, T0 - 1e-4)) / 2e-4 == pytest.approx(-beta, rel=1e-6)


# ---- P3: Seabra Tabela 2.3 -------------------------------------------------------------------------------------------

SEABRA = [(re.search(r"p=([\d.]+) GPa", r["quantity"]).group(1), r["value"].split()[0])
          for r in _rows("SeabraCamposSottomayor2002")]


@pytest.mark.parametrize("p_GPa, printed", SEABRA)
def test_P3_seabra_reduced_pressure(p_GPa, printed):
    """alpha q = 1 - exp(-alpha p), alpha 20.0e-9 1/Pa; the inputs are exact (chosen), the half unit of the 6th digit."""
    alpha = 20.0e-9
    assert abs(alpha * reduced_pressure(float(p_GPa) * 1e9, alpha_per_Pa=alpha) - float(printed)) <= half_unit(printed)


# ---- P4: Bair 2019 p. 303 --------------------------------------------------------------------------------------------

BAIR = {r["quantity"]: r["value"] for r in _rows("Bair2019")}
BAIR_IN = {"mu0_Pa_s": BAIR["mu0"], "u_mean_m_per_s": "0.25", "h_N_m": BAIR["h_N (Eq. 1.18)"] + "e-9",
           "G_Pa": BAIR["G (Carreau)"] + "e3", "n": BAIR["n"]}


@pytest.mark.parametrize("out, key", [("Gamma", "Gamma = mu0 u/(h_N G)"), ("kappa", "kappa Eq. (12.1)")])
def test_P4_bair_shear_thinning(out, key):
    printed = BAIR[key]
    f = lambda **x: shear_thinning_factor(**x)[out]                                  # noqa: E731
    assert abs(f(**{k: float(v) for k, v in BAIR_IN.items()}) - float(printed)) <= tolerance(f, printed, BAIR_IN)


@pytest.mark.xfail(strict=True, reason="F-LU-10: h_NN printed 167 nm; 222/1.3230 = 167.8 and 222/1.32 = 168.2")
def test_P4_bair_h_NN_printed():
    """h_NN = h_N/kappa with the printed h_N and either the recomputed (1.3230) or the printed (1.32) kappa: neither
    rounds to the printed 167 nm (a truncation)."""
    printed = BAIR["h_NN = h_N/kappa"]
    kappa = shear_thinning_factor(**{k: float(v) for k, v in BAIR_IN.items()})["kappa"]
    for k in (kappa, float(BAIR["kappa Eq. (12.1)"])):
        assert abs(222.0 / k - float(printed)) <= half_unit(printed)


def test_P4_newtonian_limit():
    assert shear_thinning_factor(mu0_Pa_s=0.1, u_mean_m_per_s=1.0, h_N_m=1e-7, G_Pa=1e4, n=1.0)["kappa"] == 1.0


# ---- P5: Walther, ISO/TR 14179-2 sec. 8.2.2 --------------------------------------------------------------------------

ISO = {r["quantity"]: r["value"] for r in _rows("ISO_TR_14179-2_2001")}


def _nu60(a_mm2_s, nu40, nu100):
    line = walther_from_two_points(313.15, nu40, 373.15, nu100, a_mm2_s=a_mm2_s)
    return walther(333.15, line)


def test_P5_walther_iso_tr_value():
    """nu(60 degC) of the ISO VG 320 oil (nu40 320, nu100 22 mm2/s), Walther with a = 0.8 mm2/s: printed 103.6."""
    vg, xl, nu40, nu100 = (v.strip() for v in ISO["oil ISO VG 320 mineral; X_L; nu40; nu100"].split(";"))
    printed = ISO["estimated oil temperature; operating viscosity (Ubbelohde-Walter)"].split(";")[1].strip()
    value = _nu60(WALTHER_A_ISO_TR_14179_2, float(nu40), float(nu100))
    assert abs(value - float(printed)) <= half_unit(printed)                          # half unit of the output alone


def test_P5_record_walther_astm_constant(record_property):
    """RECORD: the ASTM D341 constant a = 0.7 gives 103.39 mm2/s; the two constants are two published conventions."""
    value = _nu60(WALTHER_A_ASTM_D341, 320.0, 22.0)
    record_property("nu60_a07", value)
    assert value == pytest.approx(103.39, abs=0.005)


def test_walther_passes_through_its_points():
    line = walther_from_two_points(313.15, 320.0, 373.15, 22.0, a_mm2_s=0.8)
    assert walther(313.15, line) == pytest.approx(320.0, rel=1e-12)
    assert walther(373.15, line) == pytest.approx(22.0, rel=1e-12)


# ---- P6: Barus and Dowson-Higginson identities ------------------------------------------------------------------------

def test_P6_barus_and_reduced_pressure():
    """dq/dp = eta0/eta(p) for Barus, q -> 1/alpha at high pressure."""
    eta0, alpha, p, h = 0.05, 2e-8, 3e8, 1e2
    dq = (reduced_pressure(p + h, alpha_per_Pa=alpha) - reduced_pressure(p - h, alpha_per_Pa=alpha)) / (2 * h)
    assert dq == pytest.approx(eta0 / barus(p, eta0_Pa_s=eta0, alpha_per_Pa=alpha), rel=1e-6)
    assert alpha * reduced_pressure(5e9, alpha_per_Pa=alpha) == pytest.approx(1.0, abs=1e-40)


def test_P6_dowson_higginson():
    assert dowson_higginson(0.0) == 1.0
    assert dowson_higginson(1e15) == pytest.approx(1.34, rel=1e-6)
    assert dowson_higginson(1e9) == pytest.approx((5.9e8 + 1.34e9) / 1.59e9, rel=1e-15)
