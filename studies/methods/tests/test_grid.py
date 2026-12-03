"""The grid around a contact and the SlipPY step arguments (``l100_dry_contact/grid.py``).

Moved from ``tests/test_slippy_bridge.py`` (G1 of the no-bridge change) and ported to AxisForge contact geometry (G5);
the contacts and builders are those of ``tests/cases/contacts.py``.
"""
import math

import numpy as np
import pytest

from cases.contacts import (
    _6210_contacts, _all_checks, _ball, _bem, _contact, _crossed, _ellipse, _R_CYL, _tori, MM)
from studies.methods.l100_dry_contact import Grid, SPAN_X_0, bearing_contacts, hertz, surface_pair
from studies.methods.l100_dry_contact.hertz_tools import half_extents, pressure_field


@pytest.mark.parametrize("race, a_mm, b_mm, n_x, n_y", [("inner", 1.5307, 0.1666, 90, 264),
                                                         ("outer", 1.4877, 0.2025, 110, 256)])
def test_grid_of_the_6210_contacts(race, a_mm, b_mm, n_x, n_y):
    """BR3 section 5: 6210, Q 1000 N; h = b/10 rounded down to 2^-16 m, n = 2 ceil(span s / h) + 2."""
    (c,) = _6210_contacts(races=(race,))
    grid = Grid.around(c.geometry, _ellipse(a_mm, b_mm))
    assert grid.h == 2.0**-16 and grid.X.shape == (n_x, n_y)
    assert grid.step_args(c) == {"normal_load": 1000.0}


def test_grid_origin_on_the_centre_node():
    """The contact centre is node (n_x//2, n_y//2); the +x side is the short one and still reaches span_x b."""
    (c,) = _6210_contacts(races=("inner",))
    grid = Grid.around(c.geometry, _ellipse(1.5307, 0.1666))
    n_x, n_y = grid.X.shape
    assert grid.X[n_x // 2, 0] == 0.0 and grid.Y[0, n_y // 2] == 0.0
    assert grid.X.max() >= SPAN_X_0 * 0.1666 * MM and -grid.X.min() > grid.X.max()


def test_grid_of_a_roller_line_contact(roller_10):
    """BR3 section 5: roller line contact b 0.0688 mm -> h 2^-18 m, n_x 148, n_y 16; period 16 h = 61.04 um;
    load on the strip 100 000 N/m x period = 6.10 N."""
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    grid = Grid.around(c.geometry, _ellipse(math.inf, 0.0688))
    assert grid.h == 2.0**-18 and grid.X.shape == (148, 16)
    assert grid.length_y_m == 16 * 2.0**-18
    assert grid.step_args(c, max_it=50) == {"normal_load": pytest.approx(1e5 * 16 * 2.0**-18, rel=1e-12),
                                            "periodic_geometry": True, "periodic_axes": (False, True),
                                            "max_it": 50}


def test_grid_of_the_fzg_h501_line_contact():
    """BR2: FZG H501 at C, b 0.08519 mm -> h 2^-17, n_x 92, n_y 16; 75 697.52 N/m on 16 h = 9.24 N."""
    c = _contact((14.20546 * MM, math.inf), (21.30819 * MM, math.inf), 75697.52, line=True)
    grid = Grid.around(c.geometry, _ellipse(math.inf, 0.08519))
    assert grid.h == 2.0**-17 and grid.X.shape == (92, 16)
    assert grid.step_args(c)["normal_load"] == pytest.approx(75697.52 * 16 * 2.0**-17, rel=1e-12)


def test_grid_covers_a_rotated_ellipse():
    """Two equal crossed cylinders at 0.8 rad: psi = 0.4 (the bisector). The domain covers the bounding box of
    the ellipse (b along psi, a across it), found here by sampling its boundary."""
    c = _contact((10 * MM, math.inf), (10 * MM, math.inf), 1.0, angle=0.8)
    assert c.geometry.psi == pytest.approx(0.4, rel=1e-12)
    a, b = 1.0 * MM, 0.2 * MM
    t = np.linspace(0.0, 2 * math.pi, 100001)
    x = b * np.cos(t) * math.cos(c.geometry.psi) - a * np.sin(t) * math.sin(c.geometry.psi)
    y = b * np.cos(t) * math.sin(c.geometry.psi) + a * np.sin(t) * math.cos(c.geometry.psi)
    grid = Grid.around(c.geometry, _ellipse(a / MM, b / MM, psi=c.geometry.psi))
    for coord, extent, span in ((grid.X, x.max(), SPAN_X_0), (grid.Y, y.max(), 1.3)):
        assert coord.max() >= span * extent and coord.max() - grid.h < span * extent + 1e-12   # tight on +side
    assert grid.X.max() > 2 * SPAN_X_0 * b                                    # wider than the unrotated b


def test_grid_spacing_is_dyadic_and_never_coarser():
    c = _ball()
    assert Grid.around(c.geometry, _ellipse(0.2, 0.1), h=3e-6).h == 2.0**-19          # 1.9 um <= 3 um
    assert Grid.around(c.geometry, _ellipse(0.2, 0.1), h=2.0**-19).h == 2.0**-19


@pytest.mark.parametrize("ellipse, h, match", [
    (_ellipse(0.2, 0.0), None, "minor semi-axis b"),
    (_ellipse(0.2, math.nan), None, "minor semi-axis b"),
    (_ellipse(0.2, 0.1), -1e-6, "h must be positive"),
    (_ellipse(0.2, 0.1), math.inf, "h must be positive"),
    (_ellipse(math.inf, 0.1), None, "finite major semi-axis"),
])
def test_grid_around_refuses(ellipse, h, match):
    c = _ball()
    with pytest.raises(ValueError, match=match):
        Grid.around(c.geometry, ellipse, h=h)


_h = 2.0**-20


_x, _y = np.meshgrid(np.arange(4) * _h, np.arange(3) * _h, indexing="ij")


@pytest.mark.parametrize("X, Y, h, match", [
    (_x, _y[:, :2], _h, "same shape"),
    (_x, _y, 0.0, "h must be positive"),
    (_x / _h * 1e-6, _y / _h * 1e-6, 1e-6, "power of two"),                    # consistent but not dyadic
    (_x.T, _y.T, _h, "X must vary only along axis 0"),                         # axes swapped
    (_x, _y, 2 * _h, "step of X"),
    (_x, 2 * _y, _h, "step of Y"),
])
def test_hand_built_grid_is_checked(X, Y, h, match):
    with pytest.raises(ValueError, match=match):
        Grid(X=X, Y=Y, h=h)


@pytest.mark.parametrize("contrary", [{"periodic_geometry": False}, {"periodic_axes": (False, False)},
                                      {"periodic_axes": True}])
def test_step_args_refuses_a_non_periodic_line(roller_10, contrary):
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    grid = Grid.around(c.geometry, _ellipse(math.inf, 0.0688))
    with pytest.raises(ValueError, match="a line contact needs"):
        grid.step_args(c, **contrary)


def test_step_args_refuses_another_load():
    """The load is contact.load (one source): normal_load from the caller is refused (C11)."""
    c = _ball()
    with pytest.raises(ValueError, match="normal_load not accepted"):
        Grid.around(c.geometry, _ellipse(0.2, 0.1)).step_args(c, normal_load=1.0)


@pytest.mark.parametrize("kwargs", [{"interference": 1e-6}, {"mean_gap": 2e-6, "method": "rey"},
                                    {"off_set_x": 3e-6}, {"off_set_y": -3e-6}],
                         ids=["interference", "mean_gap", "off_set_x", "off_set_y"])
def test_step_args_passes_slippy_options_through(kwargs):
    """C11 (José, 2026-10-27): the SlipPY options reach StaticStep unchanged; with interference or mean_gap the load
    is an output, so no normal_load; with only an offset the load is still contact.load (SlipPY StaticStep,
    static_step.py:140-142: exactly one of normal_load, interference, mean_gap)."""
    c = _ball(7.0)
    args = Grid.around(c.geometry, _ellipse(0.2, 0.1)).step_args(c, **kwargs)
    displacement = "interference" in kwargs or "mean_gap" in kwargs
    assert args == (kwargs if displacement else {"normal_load": 7.0, **kwargs})


def test_step_args_line_with_interference_keeps_the_periodic_flags(roller_10):
    """A line contact under interference control: the line-contact flags stay (they define the contact), no load."""
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    args = Grid.around(c.geometry, _ellipse(math.inf, 0.0688)).step_args(c, interference=1e-6)
    assert args == {"interference": 1e-6, "periodic_geometry": True, "periodic_axes": (False, True)}


def test_step_args_point_with_periodic_flags_keeps_the_full_load():
    c = _ball(7.0)
    args = Grid.around(c.geometry, _ellipse(0.2, 0.1)).step_args(c, periodic_geometry=True, periodic_axes=(True, True))
    assert args == {"normal_load": 7.0, "periodic_geometry": True, "periodic_axes": (True, True)}


@pytest.mark.parametrize("use_frequency_domain", [True, False])
def test_crossed_cylinders_at_45_deg_on_the_contact_axes_and_principal_grids(use_frequency_domain, tmp_path):
    """Two equal cylinders crossed at 45 deg: kappa_max,min = (1 +- sqrt(2)/2)/R (Johnson 1985 p. 86: A, B =
    (1 -+ 1/sqrt 2)/2R, kappa = 2A, 2B); psi = 22.5 deg, the bisector of the cylinder axes, derived from Eqs.
    (4.1)-(4.3) with K = (1/R) [[3/2, 1/2], [1/2, 1/2]] (Mohr circle) and Fig. 4.1, p. 86.

    Solved on the grid on the contact axes (gamma = 0, measured on interpolated cuts at psi) and on the principal grid
    (gamma = psi, measured on grid lines): p0, a, b and the load agree within 1 % between the two and each is
    within 3 % of Hertz; psi (from the contact x axis) is recorded the same, only grid_angle_rad differs. The 1 % is a
    discretisation bound at b/h 14.8 (b: 0.73 % frequency kernel, 0.44 % spatial, C9 review); with the frequency
    kernel it also holds the images, whose lattice turns with the grid (R-509). A wrong rotation shows as tens of %.
    The approach is global and insensitive to the edge: the same on both grids within 1e-3 on the spatial kernel."""
    c = _crossed(math.pi / 4)
    assert c.geometry.kappa_max == pytest.approx((1 + math.sqrt(2) / 2) * MM / _R_CYL, rel=1e-12)  # 1/mm
    assert c.geometry.kappa_min == pytest.approx((1 - math.sqrt(2) / 2) * MM / _R_CYL, rel=1e-12)
    assert c.geometry.psi == pytest.approx(math.radians(22.5), rel=1e-12)
    axes, principal = (_bem(c, tmp_path / str(k), use_frequency_domain=use_frequency_domain, angle=angle)
                         for k, angle in enumerate((0.0, "principal")))
    assert (axes.grid.angle, principal.grid.angle) == (0.0, c.geometry.psi)
    assert axes.hertz.b_m / axes.grid.h >= 10 and principal.grid.h == axes.grid.h
    for key in ("p0", "a", "b", "load"):
        assert getattr(principal, key) == pytest.approx(getattr(axes, key), rel=0.01), key
    if not use_frequency_domain:
        assert principal.delta == pytest.approx(axes.delta, rel=1e-3)
    for res in (axes, principal):
        assert all(abs(err) <= 0.03 for err in (res.err_p0, res.err_a, res.err_b)) and _all_checks(res)
    rec_b, rec_p = axes.record(), principal.record()
    assert rec_b["psi_rad"] == rec_p["psi_rad"] == c.geometry.psi
    assert (rec_b["grid_angle_rad"], rec_p["grid_angle_rad"]) == (0.0, c.geometry.psi)


def test_crossed_cylinders_at_minus_45_deg(tmp_path):
    """Body 2 at -45 deg gives Kxy < 0, psi = -22.5 deg. The sign of psi is the AxisForge `Contact.angle` convention (positive from x
    toward y, as Contact.angle); Johnson Eq. (4.5) holds only cos 2 alpha and does not fix it. The solve on the
    principal grid at -22.5 deg checks that Contact.psi and Body.profile agree: a mismatch would put the cuts 45 deg
    off the ellipse."""
    c = _crossed(-math.pi / 4)
    assert c.geometry.psi == pytest.approx(math.radians(-22.5), rel=1e-12)
    res = _bem(c, tmp_path, use_frequency_domain=False, angle="principal")
    assert res.grid.angle == c.geometry.psi
    assert all(abs(err) <= 0.03 for err in (res.err_p0, res.err_a, res.err_b)) and _all_checks(res)


def test_principal_grid_of_the_6210_inner_contact_is_the_contact_axes_grid(inner_6210, tmp_path):
    """psi = 0 (bearing): angle="principal" gives gamma = 0, the same grid and the same solution (rel 1e-12: two
    SlipPY solves, pyfftw may plan them differently)."""
    axes, principal = (_bem(inner_6210, tmp_path / str(k), angle=angle)
                         for k, angle in enumerate((0.0, "principal")))
    assert principal.grid.angle == 0.0
    np.testing.assert_array_equal(principal.grid.X, axes.grid.X)
    np.testing.assert_allclose(principal.p, axes.p, rtol=1e-12, atol=0.0)
    for key in ("p0", "a", "b", "delta"):
        assert getattr(principal, key) == pytest.approx(getattr(axes, key), rel=1e-12, abs=0.0), key


@pytest.mark.parametrize("gamma", [0.5, -1.2, math.pi / 2])
def test_profiles_and_hertz_on_a_turned_grid(gamma):
    """A node at grid coordinates (Xg, Yg) lies at contact-axes (Xg cos g - Yg sin g, Xg sin g + Yg cos g): there each
    body's profile is Body.profile at its own angle on the contact axes, and the Hertz pressure is the same there
    (rel 1e-12)."""
    c = _tori()
    hz = hertz(c.geometry, c.load, c.materials)
    grid = Grid.around(c.geometry, hz, angle=gamma)
    cg, sg = math.cos(gamma), math.sin(gamma)
    X_b, Y_b = grid.X * cg - grid.Y * sg, grid.X * sg + grid.Y * cg
    s1, s2 = surface_pair(c, grid, name=f"turned_{gamma:.3f}")
    g = c.geometry                                              # AxisForge bodies in mm: coordinates / MM, heights * MM
    np.testing.assert_allclose(s1.profile, g.body1.profile(X_b / MM, Y_b / MM) * MM, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(s2.profile, g.body2.profile(X_b / MM, Y_b / MM, g.angle) * MM, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(pressure_field(hz, hz.psi, grid.X, grid.Y, grid.angle), pressure_field(hz, hz.psi, X_b, Y_b), rtol=1e-12, atol=1e-6)


def test_line_contact_on_a_turned_grid_is_refused(roller_10):
    """The strip of a line contact is periodic along grid y: its line must lie there (gamma = psi = 0)."""
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    hz = hertz(c.geometry, c.load, c.materials)
    assert Grid.around(c.geometry, hz, angle="principal").angle == 0.0
    with pytest.raises(ValueError, match="line along grid y"):
        Grid.around(c.geometry, hz, angle=0.1).step_args(c)


@pytest.mark.parametrize("angle", [-math.pi / 2, 2.0])
def test_grid_angle_is_checked(angle):
    c = _tori()
    g = Grid.around(c.geometry, hertz(c.geometry, c.load, c.materials))
    with pytest.raises(ValueError, match="angle must be in"):
        Grid(X=g.X, Y=g.Y, h=g.h, angle=angle)


def test_grid_around_refuses_an_unknown_angle_name():
    c = _tori()
    with pytest.raises(ValueError, match="'principal'"):
        Grid.around(c.geometry, hertz(c.geometry, c.load, c.materials), angle="major")


def test_pair_span_gives_the_inlet_and_outlet_sides_and_keeps_the_origin_on_a_node():
    """span_x = (inlet, outlet): nodes from -ceil(inlet X_half / h) to +ceil(outlet X_half / h); the origin is node
    ceil(inlet X_half / h) (not n_x // 2); the other axis and the spacing are those of the scalar span."""
    (c,) = _6210_contacts(races=("inner",))
    hz = _ellipse(1.5307, 0.1666)
    pair = Grid.around(c.geometry, hz, span_x=(4.5, 1.5))
    X_half = 0.1666 * MM
    k_in, k_out = math.ceil(4.5 * X_half / pair.h), math.ceil(1.5 * X_half / pair.h)
    assert pair.X.shape[0] == k_in + k_out + 1 and pair.X[k_in, 0] == 0.0
    assert pair.X[0, 0] == -k_in * pair.h and pair.X[-1, 0] == k_out * pair.h
    (inlet, outlet), span_y = pair.spans(hz, per_side=True)
    assert 4.5 <= inlet < 4.5 + pair.h / X_half and 1.5 <= outlet < 1.5 + pair.h / X_half
    scalar = Grid.around(c.geometry, hz)
    assert pair.h == scalar.h and pair.X.shape[1] == scalar.X.shape[1] and span_y == scalar.spans(hz)[1]


def test_scalar_span_is_unchanged_by_the_pair_option():
    """The scalar path keeps its shape and its sides (the 6210 inner race of BR3 section 5)."""
    (c,) = _6210_contacts(races=("inner",))
    hz = _ellipse(1.5307, 0.1666)
    grid = Grid.around(c.geometry, hz, span_x=3.0)
    assert grid.X.shape[0] % 2 == 0 and grid.X[grid.X.shape[0] // 2, 0] == 0.0
    assert grid.spans(hz)[0] == grid.X.max() / (0.1666 * MM) >= 3.0
    (inlet, outlet), _ = grid.spans(hz, per_side=True)
    assert inlet > outlet and inlet - outlet == pytest.approx(grid.h / (0.1666 * MM))


def test_a_span_that_is_a_whole_number_of_intervals_gains_no_node():
    """An inlet chosen as n h is not lengthened by round-off: with X_half = 127 h / 4.5 the inlet 4.5 X_half / h rounds
    to 127.00000000000001, which a plain ceil would take to 128 intervals."""
    line = _contact((10 * MM, math.inf), (math.inf, math.inf), 1e5, line=True)
    h = 2.0**-18
    hz = _ellipse(math.inf, 127 * h / 4.5 / MM)              # a line: X_half = b = 127 h / 4.5
    X_half = half_extents(hz, hz.psi, 0.0)[0]
    assert 4.5 * X_half / h > 127                              # the round-off the tolerance absorbs
    pair = Grid.around(line.geometry, hz, h=h, span_x=(4.5, 1.5))
    assert pair.X[0, 0] == -127 * h and pair.X[-1, 0] == 43 * h and pair.X.shape[0] == 171


@pytest.mark.parametrize("pair", [(0.0, 1.5), (4.5, -1.0)])
def test_pair_span_must_be_positive(pair):
    (c,) = _6210_contacts(races=("inner",))
    with pytest.raises(ValueError, match="span_x"):
        Grid.around(c.geometry, _ellipse(1.5307, 0.1666), span_x=pair)


def test_the_dry_solve_refuses_a_grid_with_a_pair_span():
    """The dry measures count from node n_x // 2: a pair-span grid is for the EHL step."""
    (c,) = _6210_contacts(races=("inner",))
    pair = Grid.around(c.geometry, _ellipse(1.5307, 0.1666), span_x=(4.5, 1.5))
    with pytest.raises(ValueError, match="origin"):
        pair.step_args(c)
