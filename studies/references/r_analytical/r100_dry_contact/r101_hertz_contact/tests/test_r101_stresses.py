"""r101 stress criteria (README section 6, S1-S6): hertz_full's stress closures against Johnson 1985.

Line contact: Appendix 4 tables 1-3 (normal pressure), Eq. (4.47), Sec. 9.2(b); circle: the axis and the surface.
Printed values are judged to half a unit of their last digit (+ the half unit of the printed position).
"""
import csv
import math
from pathlib import Path

import numpy as np
import pytest

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact import (hertz, line_stresses,
                                                                                sphere_axis_stresses,
                                                                                sphere_surface_stresses)

PUBLISHED = Path(__file__).parents[1] / "published" / "johnson1985_line_subsurface.csv"
E, NU = 210e9, 0.3
LINE = hertz((10e-3, math.inf), (20e-3, math.inf), E, NU, 1e5, line=True)     # r101's line test case
BALL = hertz(6.35e-3, math.inf, E, NU, 500.0)                                 # 12.7 mm ball on a flat


def _rows():
    with PUBLISHED.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _half_unit(text: str) -> float:
    return 0.5 * 10.0 ** -(len(text.split(".")[1]) if "." in text else 0)


def _app4():
    out = []
    for r in _rows():
        if not r["location"].startswith("Appendix 4"):
            continue
        cond = dict(c.split("=") for c in r["condition"].split(";"))
        z_a, x_a = float(cond["z/a"]), float(cond["x/a"].replace("+-", ""))
        out.append((r["location"][-7:], z_a, x_a, r["value"]))
    return out


APP4 = _app4()
# printed values 0.5 to 0.8 of a unit of the last digit away from the closed form (the 189 others within half a
# unit): misprint or rounding of the table, or of the extraction (OPEN RR-11: check the page image, PDF p. 439)
APP4_OFF = {("table 1", 0.2, 0.4): "0.59164", ("table 1", 2.0, 0.4): "0.03452", ("table 2", 0.6, 0.2): "0.83476"}


def test_published_rows():
    assert len(APP4) == 192 and {t for t, *_ in APP4} == {"table 1", "table 2", "table 3"}


@pytest.mark.parametrize("table, z_a, x_a, printed",
                         [pytest.param(*row, marks=pytest.mark.xfail(strict=True, reason=f"closed form {APP4_OFF[row[:3]]}"
                                                                     ": printed value off by more than half a unit"))
                          if row[:3] in APP4_OFF else row for row in APP4],
                         ids=[f"{t[-1]}_z{z}_x{x}" for t, z, x, _ in APP4])
def test_S1_appendix_4(table, z_a, x_a, printed):
    """Johnson App. 4 (PDF p. 439): table 1 -s_x/p0, table 2 -s_z/p0, table 3 -/+tau_zx/p0 (sign of -x), at
    +x/a and -x/a; the normal stresses are even in x, tau_xz odd (n has the sign of x: SR1a-12)."""
    b, p0 = LINE.b_m, LINE.p0_Pa
    for sign in (1.0, -1.0):
        s = line_stresses(LINE, sign * x_a * b, z_a * b if z_a > 0 else 1e-12 * b, NU)
        value = {"table 1": -s["s_xx"], "table 2": -s["s_zz"], "table 3": -sign * s["tau_xz"]}[table] / p0
        if x_a == 0 and table == "table 3":
            value = abs(value)                                   # tau_xz = 0 on the axis
        assert float(value) == pytest.approx(float(printed), abs=_half_unit(printed) + 1e-12)


def _tau1_max():
    z = np.linspace(0.5, 1.0, 50001) * LINE.b_m
    t = line_stresses(LINE, 0.0, z, NU)["tau_max"] / LINE.p0_Pa
    k = int(np.argmax(t))
    return float(t[k]), float(z[k] / LINE.b_m)


def test_S2_max_principal_shear_on_the_axis():
    """Eq. (4.47), PDF p. 112 and Table 4.1 (b/a = 0), PDF p. 109: (tau1)max = 0.30 p0 (0.300); hertz_full's own
    Deeg optimum gives the same depth."""
    t, z = _tau1_max()
    assert round(t, 3) == 0.300
    assert z == pytest.approx(float(LINE.raw["depth_of_max_shear"][0][0]) / LINE.b_m, abs=2e-5)


@pytest.mark.xfail(strict=True, reason="closed form z = 0.786 b: Johnson prints 0.78 a (4.47) and 0.785 (Table 4.1), "
                                      "both more than half a unit low (finding RR-11)")
def test_S2b_depth_of_the_max_principal_shear_as_printed():
    _, z = _tau1_max()
    assert abs(z - 0.78) <= 0.005 and abs(z - 0.785) <= 0.0005


def test_S3_max_orthogonal_shear_and_its_sign():
    """Sec. 9.2(b), PDF p. 299: max tau_zx = 0.25 p0 at (+-0.87 a, 0.50 a); tau_xz < 0 for x > 0, > 0 for x < 0
    (Eq. (4.49c), n with the sign of x: the SR1a-12 fix)."""
    x, z = np.meshgrid(np.linspace(0.6, 1.1, 501), np.linspace(0.3, 0.7, 401), indexing="ij")
    t = line_stresses(LINE, x * LINE.b_m, z * LINE.b_m, NU)["tau_xz"] / LINE.p0_Pa
    i, j = np.unravel_index(int(np.argmin(t)), t.shape)
    assert round(float(-t[i, j]), 2) == 0.25
    assert abs(x[i, j] - 0.87) <= 0.005 + 1e-3 and abs(z[i, j] - 0.50) <= 0.005 + 1e-3
    mirror = line_stresses(LINE, -x[i, j] * LINE.b_m, z[i, j] * LINE.b_m, NU)["tau_xz"] / LINE.p0_Pa
    assert float(mirror) == pytest.approx(-float(t[i, j]), abs=1e-14)


def test_S4_line_surface_equals_the_pressure():
    """s_zz = s_xx = -p(x) on the surface inside the strip (Johnson p. 102); tau_xz = 0."""
    x = np.linspace(-0.95, 0.95, 39) * LINE.b_m
    s = line_stresses(LINE, x, 1e-9 * LINE.b_m, NU)
    p = LINE.p0_Pa * np.sqrt(1 - (x / LINE.b_m) ** 2)
    np.testing.assert_allclose(s["s_zz"], -p, atol=1e-6 * LINE.p0_Pa)
    np.testing.assert_allclose(s["s_xx"], -p, atol=1e-6 * LINE.p0_Pa)


def test_S5_sphere_axis_max_shear():
    """Johnson 1985 Sec. 3.4 / Table 4.1 (b/a = 1): tau_max = 0.31 p0 at z = 0.48 a for nu = 0.3."""
    z = np.linspace(0.3, 0.7, 40001) * BALL.a_m
    t = sphere_axis_stresses(BALL, z)["tau_max"] / BALL.p0_Pa
    k = int(np.argmax(t))
    assert round(float(t[k]), 2) == 0.31 and round(float(z[k] / BALL.a_m), 2) == 0.48
    s = sphere_axis_stresses(BALL, 1e-9 * BALL.a_m)
    assert float(s["s_z"]) == pytest.approx(-BALL.p0_Pa, rel=1e-8)
    assert float(s["s_r"]) == pytest.approx(-(1 + 2 * NU) / 2 * BALL.p0_Pa, rel=1e-6)


def test_S6_sphere_surface():
    """Eq. (3.43), PDF p. 62: centre s_r = s_theta = -(1 + 2 nu) p0/2 (SR1a-21); at r = a, s_r = (1 - 2 nu) p0/3
    = -s_theta (the maximum tension)."""
    s = sphere_surface_stresses(BALL, np.array([0.0, BALL.a_m]))
    assert float(s["s_r"][0]) == pytest.approx(-(1 + 2 * NU) / 2 * BALL.p0_Pa, rel=1e-12)
    assert float(s["s_theta"][0]) == pytest.approx(-(1 + 2 * NU) / 2 * BALL.p0_Pa, rel=1e-12)
    assert float(s["s_r"][1]) == pytest.approx((1 - 2 * NU) / 3 * BALL.p0_Pa, rel=1e-12)
    assert float(s["s_theta"][1]) == pytest.approx(-(1 - 2 * NU) / 3 * BALL.p0_Pa, rel=1e-12)


def test_shape_and_body_are_checked():
    with pytest.raises(ValueError):
        line_stresses(BALL, 0.0, 1e-4, NU)
    with pytest.raises(ValueError):
        sphere_axis_stresses(LINE, 1e-4)
    with pytest.raises(ValueError):
        sphere_axis_stresses(BALL, 1e-4, body=3)
