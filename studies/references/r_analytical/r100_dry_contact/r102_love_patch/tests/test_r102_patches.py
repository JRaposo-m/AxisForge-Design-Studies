"""r102 criteria P1-P6 (README section 6): the uniform circle, the rigid flat punch and the strip of Johnson 1985.

The judges are independent of the closed forms: the Boussinesq point-load field integrated numerically (P1, P2),
r102's own Love rectangle (P3), Hooke's law and the force integral (P2, P4), and the printed rows (P5).
"""
import csv
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from studies.references.r_analytical.r100_dry_contact.r102_love_patch import (
    circle_axis_stresses, circle_displacements, flat_punch, patch_stresses, strip_stresses)

NU = 0.3
A = 1.0e-3            # loaded radius / half-width [m]
E = 2.1e11            # Young's modulus [Pa]
P_PRESS = 1.0e9       # uniform pressure [Pa]
PUBLISHED = Path(__file__).resolve().parents[1] / "published" / "johnson1985_patches.csv"
QUAD = dict(epsabs=1e-18, epsrel=1e-13, limit=200)   # epsabs: 1e-15 of the ~1e-3 m chord integrals (ur = 0 at r = 0)


# ---- P1: circle surface displacements against the Boussinesq point load, polar coordinates about the field point --

def _boussinesq_circle(r):
    """(uz, ur) at the surface point B = (r, 0) from the point-load surface displacements (Johnson (3.23): normal
    (1 - nu^2) P / (pi E s); (3.22a): tangential (1 - 2 nu)(1 + nu) P / (2 pi E s), from B towards the load).

    Polar coordinates (s, phi) about B: the element p s ds dphi cancels the 1/s, so the s integral is the chord
    length along phi (exact) and only the angle is integrated numerically. Inside (r <= a) the ray from B leaves the
    circle at s_max = -r cos(phi) + sqrt(a^2 - r^2 sin^2(phi)) (Johnson (3.28)); outside, with psi = phi - pi, the
    ray crosses the circle for |psi| <= asin(a/r) on a chord 2 sqrt(a^2 - r^2 sin^2(psi)). The radial component of
    a displacement towards the source is cos(phi) (outward from the centre positive).
    """
    cz = (1 - NU**2) * P_PRESS / (math.pi * E)
    cr = (1 - 2 * NU) * (1 + NU) * P_PRESS / (2 * math.pi * E)
    if r <= A:
        s_max = lambda phi: -r * math.cos(phi) + math.sqrt(max(A * A - (r * math.sin(phi)) ** 2, 0.0))  # noqa: E731
        kinks = [math.pi / 2, 3 * math.pi / 2]           # at r = a the chord length has a kink there
        iz = quad(s_max, 0.0, 2 * math.pi, points=kinks, **QUAD)[0]
        ir = quad(lambda phi: s_max(phi) * math.cos(phi), 0.0, 2 * math.pi, points=kinks, **QUAD)[0]
    else:
        psi1 = math.asin(A / r)
        chord = lambda psi: 2 * math.sqrt(max(A * A - (r * math.sin(psi)) ** 2, 0.0))  # noqa: E731
        iz = quad(chord, -psi1, psi1, **QUAD)[0]
        ir = quad(lambda psi: -math.cos(psi) * chord(psi), -psi1, psi1, **QUAD)[0]   # cos(phi) = -cos(psi)
    return cz * iz, cr * ir


@pytest.mark.parametrize("r_over_a", [0.0, 0.3, 0.7, 1.0, 1.5, 3.0])
def test_P1_circle_displacements_vs_boussinesq(r_over_a):
    uz_ref, ur_ref = _boussinesq_circle(r_over_a * A)
    d = circle_displacements(r_over_a * A, A, E, NU, P_PRESS)
    floor = 1e-15 * (1 - NU**2) * P_PRESS * A / E        # ur = 0 at the centre
    assert float(d["uz"]) == pytest.approx(uz_ref, rel=1e-9, abs=floor)
    assert float(d["ur"]) == pytest.approx(ur_ref, rel=1e-9, abs=floor)


def test_P1_circle_mean_displacement_vs_boussinesq():
    """Mean uz over the loaded circle = (2/a^2) int_0^a uz(r) r dr with uz from the point-load integral."""
    mean = 2 / A**2 * quad(lambda r: _boussinesq_circle(r)[0] * r, 0.0, A, epsabs=0.0, epsrel=1e-12, limit=200)[0]
    assert mean == pytest.approx(16 * (1 - NU**2) * P_PRESS * A / (3 * math.pi * E), rel=1e-9)


# ---- P2: circle axis stresses against the point-load field integrated over annuli ----------------------------------

@pytest.mark.parametrize("z_over_a", [0.1, 0.5, 1.0, 2.0, 5.0])
def test_P2_circle_axis_stresses_vs_boussinesq(z_over_a):
    """Point load P at horizontal distance s, depth z (Johnson sec. 3.2, the forms of test_r102 C3):
    s_zz = -3 P z^3 / (2 pi rho^5); s_xx + s_yy = P/(2 pi) {(1 - 2 nu) z / rho^3 - 3 z s^2 / rho^5} (the 1/r^2 terms
    cancel in the sum). On the axis s_xx = s_yy by symmetry, each half the sum; the annulus carries 2 pi s p ds."""
    z = z_over_a * A
    rho = lambda s: math.sqrt(s * s + z * z)  # noqa: E731
    s_zz = quad(lambda s: -3 * z**3 / rho(s) ** 5 * s, 0.0, A, **QUAD)[0] * P_PRESS
    s_xx = 0.5 * quad(lambda s: ((1 - 2 * NU) * z / rho(s) ** 3 - 3 * z * s * s / rho(s) ** 5) * s,
                      0.0, A, **QUAD)[0] * P_PRESS
    st = circle_axis_stresses(z, A, NU, P_PRESS)
    assert float(st["zz"]) == pytest.approx(s_zz, rel=1e-9)
    assert float(st["rr"]) == pytest.approx(s_xx, rel=1e-9)
    assert float(st["tt"]) == pytest.approx(s_xx, rel=1e-9)


def test_P2_surface_stresses_by_hookes_law():
    """(3.31)-(3.32): inside the circle e_r = e_theta = ur/r (uniform), s_zz = -p; Hooke's law with s_rr = s_tt
    gives s_rr = (E e_r - nu p) / (1 - nu)."""
    e_r = float(circle_displacements(0.5 * A, A, E, NU, P_PRESS)["ur"]) / (0.5 * A)
    st = circle_axis_stresses(0.0, A, NU, P_PRESS)
    assert float(st["rr"]) == pytest.approx((E * e_r - NU * P_PRESS) / (1 - NU), rel=1e-12)
    assert float(st["zz"]) == pytest.approx(-P_PRESS, rel=1e-12)


# ---- P3: strip against r102's long rectangle; (2.28), (2.29) ---------------------------------------------------------

STRIP_POINTS = [(0.0, 1.0), (0.5, 0.3), (1.0, 0.5), (2.0, 1.5)]


def _p3_miss(k, xa, za, gap, printed, computed):
    """Strict xfail of a P3 row that missed on the first run (README section 6, P3 result)."""
    return pytest.param(xa, za, k, marks=pytest.mark.xfail(strict=True, reason=(
        f"MISS of P3 (1e-5 p, plan refs_p1 item 10): rectangle {printed}, strip {computed}; {k} at ({xa} a, {za} a) "
        f"differs by {gap} p; cause found after the run: round-off of the b = 1e6 a corner sum (sweep: b = 1e5 a "
        "passes), not the strip")))


P3_MISS = {("xx", 0.5, 0.3): ("3.4e-5", "-0.563468", "-0.563502"),
           ("zz", 0.5, 0.3): ("3.4e-5", "-0.966825", "-0.966790"),
           ("xz", 0.5, 0.3): ("1.8e-5", "-0.072034", "-0.072016"),
           ("xz", 1.0, 0.5): ("1.5e-4", "-0.299734", "-0.299586")}
P3_ROWS = [_p3_miss(k, xa, za, *P3_MISS[(k, xa, za)]) if (k, xa, za) in P3_MISS else (xa, za, k)
           for xa, za in STRIP_POINTS for k in ("xx", "zz", "xz", "yy")]


@pytest.mark.parametrize("xa, za, k", P3_ROWS)
def test_P3_strip_vs_long_rectangle(xa, za, k):
    """The strip is Love's rectangle with b = 1e6 a on its mid-plane y = 0 (only s_xx, s_yy feel the ends:
    2 (1 - 2 nu) a p / (pi b))."""
    s = strip_stresses(xa * A, za * A, A, NU, P_PRESS)
    rect = patch_stresses(xa * A, 0.0, za * A, A, 1e6 * A, NU, P_PRESS)
    assert float(s[k]) == pytest.approx(float(rect[k]), abs=1e-5 * P_PRESS)


@pytest.mark.parametrize("xa, za", STRIP_POINTS)
def test_P3_strip_principal_stresses(xa, za):
    """Mohr's circle of (2.27) gives (2.28) s_1,2 = -(p/pi)(alpha -/+ sin alpha) and (2.29) tau_1 = (p/pi) sin alpha."""
    s = strip_stresses(xa * A, za * A, A, NU, P_PRESS)
    alpha = math.atan2(za, xa - 1.0) - math.atan2(za, xa + 1.0)      # angle subtended by the strip
    centre, radius = (s["xx"] + s["zz"]) / 2, math.hypot((s["xx"] - s["zz"]) / 2, s["xz"])
    assert centre + radius == pytest.approx(-P_PRESS / math.pi * (alpha - math.sin(alpha)), rel=1e-12)
    assert centre - radius == pytest.approx(-P_PRESS / math.pi * (alpha + math.sin(alpha)), rel=1e-12)
    assert radius == pytest.approx(P_PRESS / math.pi * math.sin(alpha), rel=1e-12)


# ---- P4: punch identities --------------------------------------------------------------------------------------------

def test_P4_punch_identities():
    P = 5.0e3
    d = flat_punch(np.array([0.0, 0.5 * A, A]), A, P, E, NU)
    assert P == pytest.approx(2 * math.pi * A**2 * d["p0"], rel=1e-12)                             # (3.37)
    assert d["k_n"] == pytest.approx(2 * A * E / (1 - NU**2), rel=1e-12)
    np.testing.assert_allclose(P / d["uz"], d["k_n"], rtol=1e-12, atol=0)                         # (3.36)
    # the pressure p0 a (a - r)^(-1/2) (a + r)^(-1/2) integrates to P: the edge singularity is QUADPACK's weight
    force = quad(lambda r: 2 * math.pi * r * d["p0"] * A / math.sqrt(A + r), 0.0, A, weight="alg", wvar=(0.0, -0.5),
                 epsabs=0.0, epsrel=1e-13)[0]
    assert force == pytest.approx(P, rel=1e-12)


# ---- P5: printed rows ------------------------------------------------------------------------------------------------

def _rows():
    with PUBLISHED.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _printed(text):
    """The printed value: a decimal, or a formula in pi and nu written as printed ('16/(3 pi)', '-(1+2nu)/2')."""
    expr = re.sub(r"(?<=[\d)])\s*(?=[a-z(])", "*", text)           # implicit products: '3 pi' -> '3*pi'
    return float(eval(expr, {"__builtins__": {}}, {"pi": math.pi, "nu": NU}))  # noqa: S307 (own data file)


def _tau1(xa, za):
    s = strip_stresses(xa * A, za * A, A, NU, P_PRESS)
    return math.hypot((s["xx"] - s["zz"]) / 2, s["xz"]) / P_PRESS


def _computed(row):
    """The code's value of the row's dimensionless quantity."""
    sc, sp = (1 - NU**2) * P_PRESS * A / E, (1 - NU**2) / E
    key = (row["case"], row["quantity"])
    if key[1] == "uz(0) E/((1-nu^2) p a)":
        return float(circle_displacements(0.0, A, E, NU, P_PRESS)["uz"]) / sc
    if key[1] == "uz(a) E/((1-nu^2) p a)":
        return float(circle_displacements(A, A, E, NU, P_PRESS)["uz"]) / sc
    if key[1] == "mean uz E/((1-nu^2) p a)":
        uz = lambda r: float(circle_displacements(r, A, E, NU, P_PRESS)["uz"])  # noqa: E731
        return 2 / A**2 * quad(lambda r: uz(r) * r, 0.0, A, epsabs=0.0, epsrel=1e-12, limit=200)[0] / sc
    if key[1] == "sr/p = st/p":
        return float(circle_axis_stresses(0.0, A, NU, P_PRESS)["rr"]) / P_PRESS
    if key[1] == "sz/p" and key[0].startswith("eq3.32"):
        return float(circle_axis_stresses(0.0, A, NU, P_PRESS)["zz"]) / P_PRESS
    if key[1] == "uz E/((1-nu^2) p0 a)":
        d = flat_punch(0.3 * A, A, 1.0e3, E, NU)
        return float(d["uz"]) / (sp * d["p0"] * A)
    if key[1] == "P/(a^2 p0)":
        return 1.0e3 / (A**2 * flat_punch(0.0, A, 1.0e3, E, NU)["p0"])
    if key[1] == "sx/p":
        return float(strip_stresses(0.0, A, A, NU, P_PRESS)["xx"]) / P_PRESS
    if key[1] == "sz/p":
        return float(strip_stresses(0.0, A, A, NU, P_PRESS)["zz"]) / P_PRESS
    if key[1] == "tau1 max/p":
        return _tau1(0.0, 1.0)                                        # on the semicircle alpha = pi/2
    raise KeyError(key)


@pytest.mark.parametrize("row", _rows(), ids=lambda r: f"{r['id']}:{r['quantity']}")
def test_P5_printed_rows(row):
    value = _computed(row)
    if row["kind"] == "computed":                                      # 5 printed digits: half a unit of the last
        decimals = len(row["value"].split(".")[1])
        assert abs(value - float(row["value"])) <= 0.5 * 10.0 ** -decimals
    elif row["quantity"].startswith("mean"):                           # a quadrature, as in P1
        assert value == pytest.approx(_printed(row["value"]), rel=1e-9)
    else:
        assert value == pytest.approx(_printed(row["value"]), rel=1e-12)


def test_P5_tau1_is_largest_on_the_semicircle():
    """(2.29): tau_1 = (p/pi) sin(alpha) is p/pi on the semicircle x^2 + z^2 = a^2 and smaller elsewhere."""
    for t in (0.3, 1.0, 2.2):
        assert _tau1(math.cos(t), math.sin(t)) == pytest.approx(1 / math.pi, rel=1e-12)
    xs, zs = np.meshgrid(np.linspace(-3, 3, 61), np.linspace(0.05, 3, 60))
    s = strip_stresses(xs * A, zs * A, A, NU, P_PRESS)
    assert np.max(np.hypot((s["xx"] - s["zz"]) / 2, s["xz"])) / P_PRESS <= (1 + 1e-12) / math.pi


# ---- P6: bad input ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("call", [
    lambda: circle_displacements(0.1, 0.0, E, NU), lambda: circle_displacements(0.1, A, -E, NU),
    lambda: circle_displacements(-0.1, A, E, NU), lambda: circle_displacements(0.1, A, E, 0.51),
    lambda: circle_axis_stresses(-1e-6, A, NU), lambda: circle_axis_stresses(1e-6, A, -1.0),
    lambda: flat_punch(-1e-6, A, 1.0, E, NU), lambda: flat_punch(0.0, A, 1.0, 0.0, NU),
    lambda: strip_stresses(0.0, -1e-6, A, NU), lambda: strip_stresses(0.0, 1e-6, -A, NU)])
def test_P6_rejects_bad_input(call):
    with pytest.raises(ValueError):
        call()


def test_incompressible_and_punch_edge():
    """nu = 0.5 is accepted (no radial displacement); the punch pressure is infinite at r = a and 0 outside."""
    assert float(circle_displacements(0.5 * A, A, E, 0.5)["ur"]) == 0.0
    p = flat_punch(np.array([A, 2 * A]), A, 1.0, E, NU)["p"]
    assert np.isinf(p[0]) and p[1] == 0.0
