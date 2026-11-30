"""r004 criteria C1-C5 (README section 6): Hernot (2000) Table 2, Appendix 1, Eqs 9-16; Harris (2007) Table 6.1."""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from studies.references.r_analytical.r000_axisforge.r004_bearing_stiffness import (
    N_POINT, hernot_fits, hertz_dimensionless, stiffness_integrals, stiffness_matrix)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"
KEYS = ("J_aa", "J_ra", "J_rr")


def _rows(name):
    with (PUBLISHED / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _unit(printed: str) -> float:
    """One unit of the last printed digit of a decimal string."""
    return 10.0 ** -(len(printed.split(".")[1]) if "." in printed else 0)


HERNOT = [(r["case"].split()[-1], r["quantity"], r["value"]) for r in _rows("hernot2000_table2.csv")]
HARRIS = [(r["case"].split()[-1], r["quantity"], r["value"]) for r in _rows("harris2007_vol1_table6_1.csv")]
FRACTION = {"1.11": 10 / 9, "1.43": 10 / 7, "1.67": 5 / 3, "3.33": 10 / 3}   # rounded labels (catalogue AF-010)


def _midpoint(eps: float, key: str, steps: int = 2 ** 18) -> float:
    """Eq. (14) by Hernot's stated rule, rectangles (midpoints) over [0, 2 pi], n = 1.5."""
    psi = (np.arange(steps) + 0.5) * (2.0 * np.pi / steps)
    f = np.maximum(0.0, 1.0 - (1.0 - np.cos(psi)) / (2.0 * eps)) ** (N_POINT - 1.0)
    return float(np.mean(f * np.cos(psi) ** KEYS.index(key)))


# ---- C1: Hernot Table 2, RECORD (D11) --------------------------------------------------------------------------

@pytest.mark.parametrize("eps, key, printed", HERNOT, ids=[f"{e}-{k}" for e, k, _ in HERNOT])
def test_C1_record_hernot_table2(eps, key, printed, record_property):
    """RECORD (D11): Hernot's rectangle step is not printed, so no tolerance; computed vs printed is recorded."""
    got = stiffness_integrals(float(eps), N_POINT)[key]
    record_property("computed", got)
    record_property("printed", printed)
    record_property("gap_units", (got - float(printed)) / _unit(printed))
    if eps in FRACTION:
        record_property("computed_at_fraction", stiffness_integrals(FRACTION[eps], N_POINT)[key])
    # certain: the quadrature is Eq. (14) itself (a fine rectangle rule converges to it, error ~ h^1.5 ~ 1e-7)
    assert got == pytest.approx(_midpoint(float(eps), key), abs=1e-6)


# ---- C2: Appendix 1 fits within 1 % ----------------------------------------------------------------------------

C2_EPS = sorted({float(e) for e, _, _ in HERNOT} | set(np.geomspace(0.01, 100.0, 41).tolist()))


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("eps", C2_EPS, ids=[f"{e:.4g}" for e in C2_EPS])
def test_C2_fits_within_1_percent(eps, key):
    exact = stiffness_integrals(eps, N_POINT)[key]
    if key == "J_ra" and exact < 5e-3:
        pytest.skip("Hernot: the gap exceeds 1 % only for J_ra < 5e-3 (excluded as printed)")
    assert abs(hernot_fits(eps)[key] / exact - 1.0) <= 0.01


# ---- C3: K delta = F (Eq. 12 vs Eq. 9) and K_T = n K (Eq. 16) --------------------------------------------------

Z, K_BALL = 16, 423000.0                    # Hernot Sec. 2.3 example: Z = 16, k = 423000 N mm^-1.5 (mm, N)
ALPHA = math.radians(40.0)
DR = 0.05                                   # mm


def _da(eps, alpha=ALPHA, dr=DR):
    """delta_a giving the load distribution factor eps (Eq. 8 inverted)."""
    return (2.0 * eps - 1.0) * dr / math.tan(alpha)


C3_CASES = [(1.5, ALPHA, _da(e), DR) for e in (0.3, 0.5, 0.8, 1.0, 1.5, 5.0)] + [
    (10 / 9, ALPHA, _da(0.7), DR), (1.5, 0.0, 0.0, DR)]


def _force(n, alpha, da, dr):
    """Eq. (9): F = Z k A^n {J_a sin a, J_r cos a}, Sjovall J_a, J_r of power n (= Eq. 14 with n + 1)."""
    A = da * math.sin(alpha) + dr * math.cos(alpha)
    eps = math.inf if dr == 0.0 else 0.5 * (1.0 + da * math.tan(alpha) / dr)
    J = stiffness_integrals(eps, n + 1.0)
    return Z * K_BALL * A ** n * np.array([J["J_aa"] * math.sin(alpha), J["J_ra"] * math.cos(alpha)])


@pytest.mark.parametrize("n, alpha, da, dr", C3_CASES + [(1.5, ALPHA, 0.02, 0.0)])
def test_C3_K_delta_equals_F(n, alpha, da, dr):
    K = stiffness_matrix(Z, K_BALL, n, alpha, da, dr)["K"]
    F = _force(n, alpha, da, dr)
    assert np.max(np.abs(K @ np.array([da, dr]) - F)) <= 1e-10 * np.max(np.abs(F))


@pytest.mark.parametrize("n, alpha, da, dr", C3_CASES)
def test_C3_tangent_is_n_K(n, alpha, da, dr):
    """dF/d delta of Eq. (9) by the chain rule; dJ/d eps = n/(2 eps^2) int f^(n-1) (1 - cos psi) {1, cos psi}."""
    s, c, t = math.sin(alpha), math.cos(alpha), math.tan(alpha)
    A = da * s + dr * c
    eps = 0.5 * (1.0 + da * t / dr)
    J = stiffness_integrals(eps, n + 1.0)                    # power n: J_a, J_r
    I = stiffness_integrals(eps, n)                          # power n - 1
    J_n = np.array([J["J_aa"], J["J_ra"]])
    dJ_deps = n / (2.0 * eps ** 2) * np.array([I["J_aa"] - I["J_ra"], I["J_ra"] - I["J_rr"]])
    dA = np.array([s, c])                                    # dA/d(delta_a, delta_r)
    deps = np.array([t / (2.0 * dr), -da * t / (2.0 * dr ** 2)])   # d eps/d(delta_a, delta_r), Eq. (8)
    K_T = Z * K_BALL * np.array([s, c])[:, None] * (n * A ** (n - 1.0) * np.outer(J_n, dA)
                                                     + A ** n * np.outer(dJ_deps, deps))
    nK = n * stiffness_matrix(Z, K_BALL, n, alpha, da, dr)["K"]
    assert np.max(np.abs(K_T - nK)) <= 1e-10 * np.max(np.abs(nK))


# ---- C4: Harris Table 6.1 --------------------------------------------------------------------------------------

C4_KEY = {"a*": "a_star", "b*": "b_star", "delta*": "delta_star"}
C4_CASES = [pytest.param(F, q, v, id=f"{F}-{q}") for F, q, v in HARRIS if not (F == "0.4795" and q == "delta*")]


@pytest.mark.parametrize("F_rho, quantity, printed", C4_CASES)
def test_C4_harris_table6_1(F_rho, quantity, printed):
    got = hertz_dimensionless(float(F_rho))[C4_KEY[quantity]]
    assert abs(got - float(printed)) <= _unit(printed)


def test_C4_record_delta_star_0_4795(record_property):
    """RECORD (AF-F9, probable misprint, not proven): delta* printed 0.9429, exact Hertz 0.94320."""
    printed = next(v for F, q, v in HARRIS if F == "0.4795" and q == "delta*")
    got = hertz_dimensionless(0.4795)["delta_star"]
    record_property("computed", got)
    record_property("printed", printed)
    assert got == pytest.approx(0.94320, abs=5e-6)


# ---- C5: eps -> inf --------------------------------------------------------------------------------------------

def test_C5_limits_at_infinity():
    limit = {"J_aa": 1.0, "J_ra": 0.0, "J_rr": 0.5}
    assert stiffness_integrals(math.inf, N_POINT) == limit
    assert hernot_fits(math.inf) == limit


@pytest.mark.parametrize("n", [N_POINT, 10 / 9, 2.0])
def test_C5_approach_as_one_over_eps(n):
    eps, p = 1e6, n - 1.0
    J = stiffness_integrals(eps, n)
    assert eps * (1.0 - J["J_aa"]) == pytest.approx(p / 2.0, rel=1e-5)
    assert eps * J["J_ra"] == pytest.approx(p / 4.0, rel=1e-5)
    assert eps * (0.5 - J["J_rr"]) == pytest.approx(p / 4.0, rel=1e-5)


# ---- validity (not a criterion) --------------------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda: stiffness_integrals(-0.1), lambda: stiffness_integrals(math.nan), lambda: stiffness_integrals(0.5, 0.9),
    lambda: hernot_fits(-1.0), lambda: stiffness_matrix(0, K_BALL, 1.5, ALPHA, 0.01, 0.01),
    lambda: stiffness_matrix(Z, 0.0, 1.5, ALPHA, 0.01, 0.01), lambda: stiffness_matrix(Z, K_BALL, 1.5, math.pi / 2, 0.01, 0.01),
    lambda: stiffness_matrix(Z, K_BALL, 1.5, ALPHA, 0.01, -0.01), lambda: hertz_dimensionless(1.0),
    lambda: hertz_dimensionless(-0.1), lambda: hertz_dimensionless(math.nan)])
def test_domain_errors(call):
    with pytest.raises(ValueError):
        call()


def test_no_ball_compressed_and_circle():
    """A <= 0 compresses no ball (K = 0); F(rho) = 0 is the circle: a* = b* = delta* = 1 (Table 6.1, first row)."""
    out = stiffness_matrix(Z, K_BALL, 1.5, ALPHA, -0.1, 0.01)
    assert out["eps"] == 0.0 and not out["K"].any()
    h = hertz_dimensionless(0.0)
    assert (h["kappa"], h["a_star"], h["b_star"], h["delta_star"]) == pytest.approx((1.0, 1.0, 1.0, 1.0), rel=1e-15)
