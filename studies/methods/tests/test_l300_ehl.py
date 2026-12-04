"""The steady EHL solve, its measures, checks and record (``l300_lubrication/ehl.py``).

The solves are small (SlipPY's own mixed-lubrication example, a 34 x 50 grid, a few seconds): they test the wiring and the
checks, not the film (that is the judge of v301-v304).
"""
import dataclasses
import math
import re

import numpy as np
import pytest
import slippy.contact as c

from studies.methods.l100_dry_contact import Grid, contact_of, hertz
from studies.methods.l100_dry_contact.static import commits
from studies.methods.l300_lubrication import REYNOLDS, SPAN_EHL, EhlResult, node_scale, read_field, solve_ehl, write_field

R, LOAD, U_MEAN, E, NU = 0.01905, 800.0, 4.0, 200e9, 0.3        # SlipPY's mixed-lubrication example
ETA0, P0, Z, RHO0 = 0.096, 1 / 5.1e-9, 0.68, 872.0
LOOSE = {"rtol_pressure": 1e-4, "rtol_interference": 1e-4}      # tiny grids: speed, not accuracy


@pytest.fixture(scope="module")
def ball():
    ct = contact_of(R, math.inf, LOAD, E=E, nu=NU, label="ehl_ball")
    hz = hertz(ct.geometry, ct.load, ct.materials)
    return ct, hz, Grid.around(ct.geometry, hz, h=2.0**-14, span_x=SPAN_EHL, span_y=3.0)


def _solve(ball, tmp_path, **kw):
    ct, hz, grid = ball
    args = dict(eta_ref=ETA0, rho_ref=RHO0, u_mean_m_per_s=U_MEAN, output_dir=tmp_path, hertz_result=hz, settings=LOOSE)
    return solve_ehl(kw.pop("contact", ct), kw.pop("grid", grid), kw.pop("viscosity", c.lubricant_models.roelands(ETA0, P0, Z)),
                     kw.pop("density", c.lubricant_models.dowson_higginson(RHO0)), **{**args, **kw})


@pytest.fixture(scope="module")
def solved(ball, tmp_path_factory):
    return _solve(ball, tmp_path_factory.mktemp("ehl"))


def test_the_grid_of_the_ehl_domain(ball):
    """The inlet side is 4.5 half-widths, the outlet side 1.5 (the nodes reach at least that far); the contact centre is a node."""
    ct, hz, grid = ball
    (inlet, outlet), _ = grid.spans(hz, per_side=True)
    assert inlet >= SPAN_EHL[0] and outlet >= SPAN_EHL[1] and inlet - SPAN_EHL[0] < grid.h / hz.b_m
    i0 = int(np.argmin(np.abs(grid.X[:, 0])))
    assert grid.X[i0, 0] == 0.0 and i0 != grid.X.shape[0] // 2


def test_a_converged_solve_balances_the_load_and_measures_the_film(solved):
    r = solved
    assert isinstance(r, EhlResult) and r.converged and r.iterations is not None and r.iterations > 0
    assert abs(r.err_load) < 1e-3 and r.load == pytest.approx(LOAD, rel=1e-3) and r.load_applied == LOAD
    assert r.p.shape == r.gap.shape == r.grid.X.shape
    assert r.h_min == r.gap.min() and 0 < r.h_min < r.h_c and r.p.min() >= 0.0
    i0, j0 = int(np.argmin(np.abs(r.grid.X[:, 0]))), int(np.argmin(np.abs(r.grid.Y[0, :])))
    assert r.h_c == r.gap[i0, j0]
    assert r.p_max == r.p.max() and r.p_max > r.hertz.p0_Pa * 0.5
    assert r.x_min > 0 and r.inlet_reach < 1e-3                   # the minimum film is at the outlet constriction


def test_the_film_is_in_the_hertz_scaling(solved):
    """H = h R_x / a^2 with R_x the radius of the ball and a the Hertz half-width (Venner and Bos 1994 p. 161)."""
    r = solved
    assert r.R_x == pytest.approx(R, rel=1e-12) and r.a_x == r.hertz.b_m
    assert r.H_c == pytest.approx(r.h_c * R / r.a_x**2, rel=1e-12) and r.H_m == pytest.approx(r.h_min * R / r.a_x**2, rel=1e-12)


def test_the_record_is_scalar_and_carries_the_settings_and_commits(solved):
    rec = solved.record()
    assert all(v is None or isinstance(v, (bool, int, float, str)) for v in rec.values())
    assert rec["converged"] is True and rec["line"] is False and rec["label"] == "ehl_ball"
    assert (rec["n_x"], rec["n_y"], rec["h_m"]) == (*solved.grid.X.shape, 2.0**-14)
    assert rec["set_max_it_pressure"] == REYNOLDS["max_it_pressure"] and rec["set_rtol_pressure"] == 1e-4
    assert rec["set_time_step"] == 0 and rec["set_relaxation_factor"] == 0.05
    assert rec["ratio_Hc_over_Hm"] == pytest.approx(solved.h_c / solved.h_min)
    assert set(solved.commits) == set(commits()) and rec["u_mean_m_per_s"] == U_MEAN


def test_the_model_log_of_slippy_is_kept(solved, tmp_path_factory):
    """SlipPY's iteration log is the source of the iteration count (it prints nothing to the console): the log of the
    solve is in ``output_dir`` and its "after N iterations" is the recorded count."""
    (log,) = tmp_path_factory.getbasetemp().glob("ehl[0-9]*/ehl_ball_*.log")     # the `solved` fixture's output_dir
    found = re.search(r"after (\d+) iterations", log.read_text(encoding="utf-8", errors="replace"))
    assert found and int(found.group(1)) == solved.iterations > 0


def test_non_convergence_raises_by_default_and_is_recorded_on_request(ball, tmp_path):
    """SlipPY returns a non-converged state and a flag (E3): two iterations are not enough."""
    capped = {**LOOSE, "max_it_pressure": 2}
    with pytest.raises(RuntimeError, match="E3"):
        _solve(ball, tmp_path, settings=capped)
    r = _solve(ball, tmp_path, settings=capped, on_fail="record")
    assert r.converged is False and r.settings["max_it_pressure"] == 2


@pytest.mark.parametrize("kw, match", [
    ({"u_mean_m_per_s": 0.0}, "E10"), ({"u_mean_m_per_s": -1.0}, "E10"),
    ({"settings": {"time_step": 1.0}}, "E9"), ({"settings": {"max_it_interference": 10}}, "E6"),
    ({"on_fail": "ignore"}, "on_fail"), ({"eta_ref": 2 * ETA0}, "E2"),
    ({"viscosity": c.lubricant_models.nd_roelands(ETA0, P0, 1.7e9, Z)}, "E2")])
def test_inputs_that_would_pass_silently_are_refused(ball, tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        _solve(ball, tmp_path, **kw)


def test_a_contact_entraining_toward_minus_x_is_refused(ball, tmp_path):
    ct, _, _ = ball
    mirrored = type(ct)(geometry=ct.geometry, load=ct.load, materials=ct.materials, label="mirrored",
                        labels={"entrainment_sign_x": -1})
    with pytest.raises(ValueError, match="E10"):
        _solve(ball, tmp_path, contact=mirrored)


def test_a_grid_off_the_contact_axes_or_without_the_origin_node_is_refused(ball, tmp_path):
    ct, hz, grid = ball
    turned = Grid(X=grid.X, Y=grid.Y, h=grid.h, angle=0.3)
    with pytest.raises(ValueError, match="angle"):
        _solve(ball, tmp_path, grid=turned)
    shifted = Grid(X=grid.X + 0.5 * grid.h, Y=grid.Y, h=grid.h)
    with pytest.raises(ValueError, match="origin"):
        _solve(ball, tmp_path, grid=shifted)


def test_a_contact_ellipse_off_the_grid_axes_is_refused(ball, tmp_path):
    """psi neither 0 nor pi/2: the bounding-box half-extent along x is not the Hertz half-width (v302 lifts it)."""
    skewed = contact_of((0.02, 0.01), (0.02, 0.01), LOAD, E=E, nu=NU, angle=0.8, label="skewed")
    assert 0 < abs(skewed.geometry.psi) < math.pi / 2
    with pytest.raises(ValueError, match="psi"):
        _solve(ball, tmp_path, contact=skewed)


def test_a_hertz_pressure_in_the_wrong_units_is_refused(ball, tmp_path):
    """E12: a Hertz pressure below 1 MPa is a unit error (SlipPY's lubricant constants are SI)."""
    _, hz, _ = ball
    with pytest.raises(ValueError, match="E12"):
        _solve(ball, tmp_path, hertz_result=dataclasses.replace(hz, p0_Pa=hz.p0_Pa * 1e-6))


def test_a_short_inlet_is_reported(ball, tmp_path):
    """E5: with the inlet edge 1 half-width away the pressure reaches it and the solve warns."""
    ct, hz, _ = ball
    short = Grid.around(ct.geometry, hz, h=2.0**-14, span_x=(1.0, 1.5), span_y=3.0)
    with pytest.warns(UserWarning, match="E5"):
        r = _solve(ball, tmp_path, grid=short, on_fail="record")
    assert r.inlet_reach > 1e-3


def test_line_strip_is_periodic_along_y(tmp_path):
    """E4, E8: a line contact is one period of a strip: the load is w x period, the Reynolds solve and the deformation are
    periodic together, and the pressure does not vary along the roller axis (a coarse strip, 60 x 16 nodes)."""
    ct = contact_of((R, math.inf), (math.inf, math.inf), 1e5, E=E, nu=NU, line=True, label="ehl_line")
    hz = hertz(ct.geometry, ct.load, ct.materials)
    grid = Grid.around(ct.geometry, hz, h=2.0**-16, span_x=SPAN_EHL, n_y_line=16)
    r = solve_ehl(ct, grid, c.lubricant_models.roelands(ETA0, P0, Z), c.lubricant_models.dowson_higginson(RHO0),
                  eta_ref=ETA0, rho_ref=RHO0, u_mean_m_per_s=U_MEAN, output_dir=tmp_path, hertz_result=hz,
                  settings=LOOSE)
    assert grid.X.shape == (60, 16) and r.converged and r.contact.geometry.line
    assert r.load_applied == pytest.approx(1e5 * grid.length_y_m) and abs(r.err_load) < 1e-3
    assert np.abs(r.p - r.p.mean(axis=1, keepdims=True)).max() <= 1e-3 * hz.p0_Pa       # uniform along y (v303 C3)
    assert np.abs(r.gap - r.gap.mean(axis=1, keepdims=True)).max() <= 1e-3 * r.h_c
    assert r.a_x == hz.b_m and r.record()["line"] is True


@pytest.mark.parametrize("n_x, span", [(33, SPAN_EHL), (129, SPAN_EHL), (257, SPAN_EHL), (449, (4.0, 1.5)), (113, (4.0, 1.5))])
def test_node_scale_gives_exactly_the_published_node_count(n_x, span):
    """The dyadic h and half-width of ``node_scale`` make ``Grid.around`` produce n_x nodes, the contact centre on a node."""
    h, a = node_scale(n_x, span)
    assert math.log2(h) == round(math.log2(h)) and 0.5 * 8e-5 < a < 2 * 8e-5
    ct = contact_of(R, math.inf, LOAD, E=E, nu=NU)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    k = a / hz.b_m                                             # the half-width is linear in R_x at fixed M: scale the radius
    ct = contact_of(R * k, math.inf, LOAD * k**2, E=E, nu=NU)
    hz = hertz(ct.geometry, ct.load, ct.materials)
    assert hz.b_m == pytest.approx(a, rel=1e-9)
    grid = Grid.around(ct.geometry, hz, h=h, span_x=span, span_y=1.0)
    assert grid.X.shape[0] == n_x and grid.h == h


def test_node_scale_refuses_nonsense():
    with pytest.raises(ValueError):
        node_scale(2)
    with pytest.raises(ValueError):
        node_scale(33, (0.0, 1.5))
    with pytest.raises(ValueError, match="no a/h"):
        node_scale(34, (4.5, 1.5))                              # the two ceil step from 34 to 32 intervals together


def test_a_stored_field_is_the_solution_in_the_scaling_of_the_sources(solved, tmp_path):
    """``write_field`` / ``read_field`` round trip: P = p / p_h, H = h R_x / a^2, X = x / a, and the film scalars of the result."""
    r = solved
    f = read_field(write_field(r, tmp_path / "sub" / "f.npz"))
    assert f["P"].shape == f["H"].shape == f["X"].shape == r.p.shape
    assert f["P"].max() == pytest.approx(r.p_max / r.hertz.p0_Pa) and f["H"].min() == pytest.approx(r.H_m)
    assert f["H_c"] == r.H_c and f["converged"] is True and f["line"] is False
    assert f["X"][int(np.argmin(np.abs(f["X"][:, 0]))), 0] == 0.0 and f["a_y_over_a_x"] == pytest.approx(1.0)
    assert {k: f[f"commit_{k}"] for k in r.commits} == r.commits
    with pytest.raises(ValueError, match="npz"):
        write_field(r, tmp_path / "f")
