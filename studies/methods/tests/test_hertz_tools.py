"""Hertz of a contact through the library wrapper over r101, and the ellipse and pressure on a turned frame
(``l100_dry_contact/hertz_tools.py``).

Moved from ``tests/test_slippy_bridge.py`` (G3 of the no-bridge change) and rewritten for the r101 result names
(``a_m``, ``b_m``, ``p0_Pa``, ``delta_m``) and the functions ``half_extents`` and ``pressure_field``; the contacts
and builders are those of ``tests/cases/contacts.py``; ported to AxisForge contact geometry in G5 (``hertz(geometry,
load, materials)``).
"""
import dataclasses
import math
from types import SimpleNamespace

from slippy.contact import hertz_full
import numpy as np
import pytest

from cases.contacts import _6210_contacts, _contact, _GAP_CASES, _hertz, MM, STEEL
from studies.methods.l100_dry_contact import bearing_contacts, hertz
from studies.methods.l100_dry_contact.hertz_tools import ContactHertz, half_extents, pressure_field


@pytest.mark.parametrize("radii, angle", _GAP_CASES)
def test_contact_and_hertz_agree_with_hertz_full_on_the_raw_radii(radii, angle):
    """SlipPY hertz_full on the per-body radii with its own angle: kappa_max, kappa_min = 1/relative_radii[0], [1];
    psi = alpha (mod pi, no pi/2 shift); E* = e_star; and the library's hertz() (equivalent body at angle 0) gives
    the same p0, sorted semi-axes and approach, so the psi rotation and SlipPY's angle agree. Needs SlipPY
    local-fixes (the omega factor 2). Cases outside the SlipPY R-534 domain (both bodies more curved across than
    along)."""
    c = _contact(radii[0], radii[1], 100.0, angle=angle)
    g = c.geometry                                              # AxisForge Contact: 1/mm
    sol = hertz_full(r1=radii[0], r2=radii[1], moduli=(STEEL["E"],) * 2, v=(STEEL["nu"],) * 2, load=100.0,
                     angle=angle)
    assert g.kappa_max == pytest.approx(MM / sol["relative_radii"][0], rel=1e-12)
    assert g.kappa_min == pytest.approx(MM / sol["relative_radii"][1], rel=1e-12)
    assert abs(math.remainder(g.psi - sol["alpha"], math.pi)) < 1e-12
    hz = hertz(c.geometry, c.load, c.materials)
    assert hz.E_star_Pa == pytest.approx(sol["e_star"], rel=1e-12)
    assert hz.p0_Pa == pytest.approx(sol["max_pressure"], rel=1e-6)
    assert [hz.b_m, hz.a_m] == pytest.approx(sorted(sol["contact_radii"]), rel=1e-6)
    assert hz.delta_m == pytest.approx(sol["total_deflection"], rel=1e-6)


def test_hertz_pressure_on_a_rotated_ellipse():
    """Johnson 1985 p. 95 (elliptical pressure, from Eq. (3.58)): p0 at the centre, 0 at b along psi and at a across it, p0 sqrt(3)/2 at b/2."""
    a, b, psi = 1.0 * MM, 0.2 * MM, 0.4
    hz = _hertz(a, b, psi)
    along, across = np.array([math.cos(psi), math.sin(psi)]), np.array([-math.sin(psi), math.cos(psi)])
    pts = np.array([[0.0, 0.0], b * along, -b * along, a * across, 0.5 * b * along, 1.01 * b * along])
    p = pressure_field(hz, hz.psi, pts[:, 0], pts[:, 1])
    assert p[0] == hz.p0_Pa
    assert p[1:4] == pytest.approx(0.0, abs=1e-6 * hz.p0_Pa)
    assert p[4] == pytest.approx(hz.p0_Pa * math.sqrt(0.75), rel=1e-12) and p[5] == 0.0


def test_hertz_pressure_of_a_line_is_a_strip():
    """Johnson 1985 Eq. (4.44): p0 sqrt(1 - (x/b)^2), independent of y (a = inf)."""
    hz = _hertz(math.inf, 0.1 * MM, line=True)
    X, Y = np.meshgrid(np.linspace(-0.15, 0.15, 7) * MM, np.linspace(-5.0, 5.0, 4) * MM, indexing="ij")
    p = pressure_field(hz, hz.psi, X, Y)
    np.testing.assert_array_equal(p, p[:, :1] * np.ones_like(p))
    np.testing.assert_allclose(p[:, 0], hz.p0_Pa * np.sqrt(np.clip(1 - (X[:, 0] / (0.1 * MM))**2, 0, None)), rtol=1e-12)


def test_hertz_pressure_integrates_to_the_load():
    """Johnson 1985 Eq. (4.27): P = (2/3) p0 pi a b, summed on a fine grid over an ellipse turned by 0.4 rad."""
    hz = _hertz(1.0 * MM, 0.2 * MM, psi=0.4)
    h = 2e-6
    x = np.arange(-1.1 * MM, 1.1 * MM, h)
    X, Y = np.meshgrid(x, x, indexing="ij")
    assert pressure_field(hz, hz.psi, X, Y).sum() * h**2 == pytest.approx(2 / 3 * hz.p0_Pa * math.pi * hz.a_m * hz.b_m, rel=1e-3)


def test_hertz_half_extents():
    hz = _hertz(1.0 * MM, 0.2 * MM, psi=0.4)
    assert half_extents(hz, hz.psi) == (math.hypot(0.2 * MM * math.cos(0.4), 1.0 * MM * math.sin(0.4)),
                                 math.hypot(0.2 * MM * math.sin(0.4), 1.0 * MM * math.cos(0.4)))
    assert half_extents(_hertz(math.inf, 0.1 * MM, line=True), 0.0) == (0.1 * MM, math.inf)


def test_hertz_record_keys():
    """The wrapper's result is the r101 result (its names, SI in the name) plus the six fields the cases read; the
    record columns ``*_ref_*`` are built from them in ``StaticResult.record`` (checked in ``test_static.py``)."""
    names = [f.name for f in dataclasses.fields(ContactHertz)]
    assert names[:4] == ["shape", "a_m", "b_m", "p0_Pa"] and "delta_m" in names and "E_star_Pa" in names
    assert names[-6:] == ["psi", "line", "size_ratio", "valid", "reason", "ends_over_b"]


def test_hertz_of_the_6210_contacts():
    """BR1 section 5, Q 1000 N, tolerances of the printed digits: inner / outer b 0.1666 / 0.2025 mm, a 1.5307 /
    1.4877 mm, p0 1873 / 1585 MPa, delta 9.76 / 9.43 um; delta_i + delta_o = 19.20 um."""
    inner, outer = (hertz(c.geometry, c.load, c.materials) for c in _6210_contacts())
    for hz, b, a, p0, delta in ((inner, 0.1666, 1.5307, 1873, 9.76), (outer, 0.2025, 1.4877, 1585, 9.43)):
        assert hz.b_m / MM == pytest.approx(b, abs=0.00005) and hz.a_m / MM == pytest.approx(a, abs=0.00005)
        assert hz.p0_Pa / 1e6 == pytest.approx(p0, abs=0.5) and hz.delta_m / 1e-6 == pytest.approx(delta, abs=0.005)
        assert hz.psi == 0.0 and not hz.line and hz.valid and hz.b_m / hz.a_m == pytest.approx(b / a, abs=1e-4)
    assert (inner.delta_m + outer.delta_m) / 1e-6 == pytest.approx(19.20, abs=0.005)


def test_hertz_of_a_roller_line_contact(roller_10):
    """BR1 section 5: roller 10 x 10 on Dpw 70, Q 1000 N inner: b 0.0688 mm, p0 925.7 MPa; no approach."""
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    hz = hertz(c.geometry, c.load, c.materials)
    assert hz.b_m / MM == pytest.approx(0.0688, abs=0.00005) and hz.p0_Pa / 1e6 == pytest.approx(925.7, abs=0.05)
    assert hz.line and hz.a_m == math.inf and math.isnan(hz.delta_m) and hz.b_m / hz.a_m == 0.0


def test_hertz_of_the_fzg_h501_line_contact():
    """BR2 section 6: FZG H501 at C, rho 14.20546 / 21.30819 mm, E 206 000 MPa, nu 0.3, w 75 697.52 N/m:
    p0 565.67 MPa."""
    c = _contact((14.20546 * MM, math.inf), (21.30819 * MM, math.inf), 75697.52, E=206e9, line=True)
    assert hertz(c.geometry, c.load, c.materials).p0_Pa / 1e6 == pytest.approx(565.67, abs=0.005)


def test_hertz_of_the_6210_inner_integrates_to_Q():
    """The Hertz pressure of the 6210 inner contact summed on a fine grid gives back Q = 1000 N."""
    (c,) = _6210_contacts(races=("inner",))
    hz = hertz(c.geometry, c.load, c.materials)
    h = hz.b_m / 100
    X, Y = np.meshgrid(np.arange(-1.05 * hz.b_m, 1.05 * hz.b_m, h), np.arange(-1.05 * hz.a_m, 1.05 * hz.a_m, h),
                       indexing="ij")
    assert pressure_field(hz, hz.psi, X, Y).sum() * h**2 == pytest.approx(1000.0, rel=1e-3)


def test_principal_grid_half_extents_are_the_semi_axes():
    assert half_extents(_hertz(1.0 * MM, 0.2 * MM, psi=0.4), 0.4, 0.4) == (0.2 * MM, 1.0 * MM)


def test_hertz_of_a_gear_contact_reports_the_flank_ends(c40_k9):
    """C12b item 3: the Hertz reference carries the four ends in half-widths; at A (on the tip of gear 2) and E (on
    the tip of gear 1) one of them is 0 < 1, so the reference is not valid, with the reason; B, C, D are valid.
    C40 at K9: d_end/b at A 128.4 / 4.69 / 0 / 154.4 (tip 1, root 1, tip 2, root 2)."""
    *_, cs = c40_k9
    for c in cs:
        hz = hertz(c.geometry, c.load, c.materials)
        assert set(hz.ends_over_b) == {"d_end_tip_1_over_b", "d_end_root_1_over_b", "d_end_tip_2_over_b",
                                       "d_end_root_2_over_b"}
        assert hz.valid == (c.labels["point"] in "BCD") and (hz.reason == "") == hz.valid
    A, E = (hertz(c.geometry, c.load, c.materials) for c in (cs[0], cs[4]))
    assert A.ends_over_b["d_end_root_1_over_b"] == pytest.approx(4.687, abs=5e-4)
    assert A.ends_over_b["d_end_tip_2_over_b"] == pytest.approx(0.0, abs=1e-9) and "d_end_tip_2_over_b" in A.reason
    assert "d_end_tip_1_over_b" in E.reason


@pytest.mark.parametrize("ratio, refused", [(1e-6, True), (1.2e-5, True), (1.3e-5, False), (0.0, False), (0.3, False)])
def test_hertz_refuses_the_slippy_dead_zone(ratio, refused):
    """Pitfall G13: SlipPY ``hertz_full`` finds no root for 0 < kappa_min/kappa_max < 1.3e-5 and raises late; the library
    refuses first. A duck-typed geometry (AxisForge's ``Contact`` itself raises on this band before the library is
    reached, issue CG5-01): kappa 0.1 / mm along x, ``ratio`` times that across, 0 a line."""
    geometry = SimpleNamespace(kappa_max=0.1, kappa_min=0.1 * ratio, psi=0.0, line=ratio == 0.0,
                               end_distances=lambda: {})
    steel = _contact(5 * MM, math.inf, 1.0).materials
    if refused:
        with pytest.raises(ValueError, match="neither a point contact"):
            hertz(geometry, 1.0, steel)
    else:
        assert hertz(geometry, 1.0, steel).a_m > 0
