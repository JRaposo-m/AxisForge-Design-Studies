"""r102 criteria (README section 6): Love 1929 limits, surface value, Boussinesq quadrature, equilibrium, symmetry."""
import math

import numpy as np
import pytest
from scipy.integrate import dblquad

from studies.references.r_analytical.r100_dry_contact.r102_love_patch import COMPONENTS, patch_stresses

NU = 0.3


def _boussinesq(x, y, z, nu, P=1.0):
    """Point load P (compressive) on the half-space: the five components printed in closed form for a point load
    (Johnson 1985 sec. 3.2; Boussinesq 1885); tau_xy is judged by equilibrium instead (README section 6, C4)."""
    rho = math.sqrt(x * x + y * y + z * z)
    r2 = x * x + y * y
    c = P / (2 * math.pi)
    return {"zz": -3 * c * z**3 / rho**5, "xz": -3 * c * x * z * z / rho**5, "yz": -3 * c * y * z * z / rho**5,
            "xx": c * ((1 - 2 * nu) / r2 * ((1 - z / rho) * (x * x - y * y) / r2 + z * y * y / rho**3)
                       - 3 * z * x * x / rho**5),
            "yy": c * ((1 - 2 * nu) / r2 * ((1 - z / rho) * (y * y - x * x) / r2 + z * x * x / rho**3)
                       - 3 * z * y * y / rho**5)}


def test_C1_long_strip_on_the_centre_line_at_depth_a():
    """Love 1929 sec. 2.6 (3), journal p. 389: -0.18169 p and -0.81831 p = -(p/pi)(pi/2 -/+ 1) at depth a."""
    s = patch_stresses(0.0, 0.0, 1.0, 1.0, 1e6, NU)
    # the strip is 2e6 a long: its ends change the centre values by about 1e-6 p (2 a / (pi L))
    assert float(s["xx"]) == pytest.approx(-(math.pi / 2 - 1) / math.pi, abs=1e-5)
    assert float(s["zz"]) == pytest.approx(-(math.pi / 2 + 1) / math.pi, abs=1e-5)
    assert round(float(s["xx"]), 5) == -0.18169 and round(float(s["zz"]), 5) == -0.81831
    assert float(s["yy"]) == pytest.approx(NU * float(s["xx"] + s["zz"]), abs=1e-6)     # plane strain far from the ends


@pytest.mark.parametrize("x, y", [(0.0, 0.0), (0.3, -0.2), (-0.9, 0.5), (1.5, 0.0)])
def test_C2_surface_value(x, y):
    """s_zz -> -p inside the patch and -> 0 outside as z -> 0+; the shears vanish on the surface."""
    s = patch_stresses(x, y, 1e-9, 1.0, 0.6, NU)
    inside = abs(x) < 1.0 and abs(y) < 0.6
    assert float(s["zz"]) == pytest.approx(-1.0 if inside else 0.0, abs=1e-6)
    assert abs(float(s["xz"])) < 1e-6 and abs(float(s["yz"])) < 1e-6


@pytest.mark.parametrize("pt", [(0.7, -0.4, 0.5), (0.05, 0.03, 0.2), (1.0, 0.6, 0.3), (-2.5, 1.7, 1.1)])
@pytest.mark.parametrize("k", ["xx", "yy", "zz", "xz", "yz"])
def test_C3_quadrature_of_the_point_load(pt, k):
    """The closed form equals the Boussinesq point-load field integrated over the rectangle (scipy dblquad); the
    point (1.0, 0.6) is on the vertical through a corner. Points are off the axes: the printed point-load forms of
    s_xx, s_yy divide by r^2 (a removable singularity the quadrature must not sample)."""
    a, b = 1.0, 0.6
    q = dblquad(lambda eta, xi: _boussinesq(pt[0] - xi, pt[1] - eta, pt[2], NU)[k], -a, a, -b, b,
                epsabs=1e-12, epsrel=1e-12)[0]
    assert float(patch_stresses(*pt, a, b, NU)[k]) == pytest.approx(q, abs=1e-9)


@pytest.mark.parametrize("pt", [(0.7, -0.4, 0.5), (0.2, 0.9, 0.3), (-1.4, -0.2, 0.8)])
def test_C4_equilibrium(pt):
    """div(sigma) = 0 by central differences (no body force); the only check of tau_xy besides symmetry."""
    h = 1e-5

    def d(k, i):
        up = [c + (h if j == i else 0.0) for j, c in enumerate(pt)]
        dn = [c - (h if j == i else 0.0) for j, c in enumerate(pt)]
        return (float(patch_stresses(*up, 1.0, 0.6, NU)[k]) - float(patch_stresses(*dn, 1.0, 0.6, NU)[k])) / (2 * h)

    for row in (("xx", "xy", "xz"), ("xy", "yy", "yz"), ("xz", "yz", "zz")):
        assert abs(sum(d(k, i) for i, k in enumerate(row))) < 1e-7


def test_C5_symmetry():
    """p even in x and y: normal stresses even in both; xz odd in x, yz odd in y, xy odd in both."""
    x, y, z = np.array([0.4, 1.3]), np.array([0.25, 0.9]), np.array([0.3, 0.7])
    s = patch_stresses(x, y, z, 1.0, 0.6, NU)
    for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
        m = patch_stresses(sx * x, sy * y, z, 1.0, 0.6, NU)
        parity = {"xx": 1, "yy": 1, "zz": 1, "xy": sx * sy, "xz": sx, "yz": sy}
        for k in COMPONENTS:
            np.testing.assert_allclose(m[k], parity[k] * s[k], rtol=0, atol=1e-14)


def test_linear_in_p_and_rejects_bad_input():
    s1, s2 = patch_stresses(0.2, 0.1, 0.4, 1.0, 1.0, NU), patch_stresses(0.2, 0.1, 0.4, 1.0, 1.0, NU, p=3.0)
    assert all(float(s2[k]) == pytest.approx(3.0 * float(s1[k]), rel=1e-14, abs=1e-16) for k in COMPONENTS)
    for bad in (dict(z=0.0), dict(a=0.0), dict(nu=0.5)):
        args = {"x": 0.0, "y": 0.0, "z": 1.0, "a": 1.0, "b": 1.0, "nu": NU} | bad
        with pytest.raises(ValueError):
            patch_stresses(**args)
