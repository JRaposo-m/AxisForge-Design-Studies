"""The static BEM solve, its measures and its record (``l100_dry_contact/static.py``).

Moved from ``tests/test_slippy_bridge.py`` (G1 of the no-bridge change), plus the two guards of the SlipPY globals
(README section 7, G7 and G8), ported to AxisForge contact geometry in G5 (``ElementContact``); the contacts and builders
are those of ``tests/cases/contacts.py``.
"""
import math

import numpy as np
import pytest
import slippy
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import ISO16281BallSolver

import axisforge.core as af_c

from cases.contacts import (
    _6210_contacts, _all_checks, _angular, _bearing, _bem, _contact, _crossed, _hertz, _T1, _T2, _tori, MM)
from studies.methods.l100_dry_contact import (Grid, Kinematics, SPAN_X_0, StaticResult, bearing_contacts, gear_contacts,
                                              hertz, surface_pair)
from studies.methods.l100_dry_contact.hertz_tools import pressure_field
from studies.methods.l100_dry_contact.static import _ids, _measure


def _static_result(contact, grid, hz):
    """A StaticResult filled by hand (the solver fills it in C6): Hertz pressure as the 'solution'."""
    s1, s2 = surface_pair(contact, grid, name=f"by_hand_{next(_ids)}")
    z1, z2 = s1.profile, s2.profile
    p = pressure_field(hz, hz.psi, grid.X, grid.Y)
    return StaticResult(contact=contact, grid=grid, z1=z1, z2=z2, gap0=-(z1 + z2), load_applied=contact.load,
                        period=math.nan, load_control="normal_load", load_found=contact.load,
                        interference=math.nan, mean_gap=math.nan, off_set_x=math.nan, off_set_y=math.nan,
                        use_frequency_domain=True, method="pk", tolerance=1e-9, converged=True,
                        solve_time=0.1, p=p, delta=hz.delta_m, p0=float(p.max()), a=hz.a_m, b=hz.b_m,
                        load=float(p.sum() * grid.h**2), apex_offset_nodes=0.0, hertz=hz, err_p0=0.0, err_a=0.0,
                        err_b=0.0, err_delta=0.0, err_load=0.0, load_ok=True, edge_clear=True, margin_ok=True,
                        resolution_ok=True, within_reference=True,
                        commits={"axisforge": "abc", "slippy": "def"})


def test_static_record_of_a_6210_contact():
    """record(): every scalar, no arrays; identification from the contact's own fields; R_x = 1/kappa_max =
    5.198 mm (BR1 section 5), R_y 165.1 mm; the Hertz values with _ref; missing commits 'unknown'."""
    (c,) = _6210_contacts(races=("inner",))
    hz = _hertz(1.5307 * MM, 0.1666 * MM, p0=1.88e9)
    rec = _static_result(c, Grid.around(c.geometry, hz), hz).record()
    assert all(v is None or isinstance(v, (bool, int, float, str)) for v in rec.values())
    assert (rec["contact"], rec["label"], rec["line"], rec["race"], rec["alpha_rad"], rec["j"]) == (
        "DeepGrooveBallFamily", "6210_inner", False, "inner", 0.0, None)
    assert rec["R_x_m"] / MM == pytest.approx(5.198, abs=0.0005) and rec["R_y_m"] / MM == pytest.approx(165.1, abs=0.05)
    assert rec["r2_x_m"] == pytest.approx(28.65 * MM) and rec["r2_y_m"] == pytest.approx(-6.604 * MM)
    assert rec["E1_Pa"] == 210e9 and rec["Q_N"] == 1000.0 and math.isnan(rec["w_N_per_m"])
    assert math.isnan(rec["period_m"]) and rec["hertz_valid"] is True
    assert (rec["n_x"], rec["n_y"], rec["h_m"]) == (90, 264, 2.0**-16)
    assert rec["span_x"] >= SPAN_X_0 and rec["span_y"] >= 1.3
    assert rec["p0_ref_Pa"] == 1.88e9 and rec["b_ref_m"] == 0.1666 * MM and rec["p0_Pa"] == pytest.approx(1.88e9)
    assert (rec["commit_axisforge"], rec["commit_slippy"], rec["commit_design_studies"]) == ("abc", "def", "unknown")
    # the Hertz reference columns keep their names and order (Q5), built from the r101 result
    assert [k for k in rec if k.endswith("_ref") or "_ref_" in k] == [
        "p0_ref_Pa", "a_ref_m", "b_ref_m", "delta_ref_m", "b_over_a_ref", "size_ratio_ref"]
    assert rec["b_over_a_ref"] == 0.1666 / 1.5307 and rec["size_ratio_ref"] == 0.05
    for key in ("body1", "body2", "kappa_max", "p", "z1", "grid", "hertz", "psi_ref_rad", "E_star_ref_Pa",
                "line_ref", "valid_ref", "load_contact"):
        assert key not in rec


def test_static_record_of_a_line_contact(roller_10):
    (c,) = bearing_contacts(roller_10, load=1000.0, races=("inner",))
    hz = _hertz(math.inf, 0.0688 * MM, line=True)
    rec = _static_result(c, Grid.around(c.geometry, hz), hz).record()
    assert rec["R_y_m"] == math.inf and math.isnan(rec["span_y"]) and rec["span_x"] >= SPAN_X_0
    assert rec["a_ref_m"] == math.inf and rec["b_over_a_ref"] == 0.0 and math.isnan(rec["delta_ref_m"])
    assert rec["k"] is None and rec["x_mm"] is None and rec["contact"] == "CylindricalRollerFamily"
    assert rec["w_N_per_m"] == pytest.approx(1e5) and math.isnan(rec["Q_N"])


def test_bem_of_the_6210_inner_contact(inner_6210, tmp_path):
    """End to end on the default (frequency-domain) kernel: p0 within 1 %, b, a and the approach within 3 % of
    Hertz; every check passes; the record carries the commits. The approach holds at the default span_y 1.3
    only: the image error of the frequency kernel is not monotonic in the domain (R-046, R-509; span_y 2.0
    gives +4.7 %)."""
    res = _bem(inner_6210, tmp_path)
    assert abs(res.err_p0) <= 0.01
    for err in (res.err_b, res.err_a, res.err_delta):
        assert abs(err) <= 0.03
    assert _all_checks(res) and res.total_displacement_z.shape == res.grid.X.shape
    rec = res.record()
    assert all(isinstance(rec[f"commit_{k}"], str) for k in ("axisforge", "slippy", "design_studies"))


def test_bem_of_the_true_raceway_against_the_local_torus(tmp_path):
    """6210 inner at alpha 40 deg (given), Q 1000 N: BEM on the true raceway within 3 % of Hertz (p0 1 %), and within
    0.1 % of the BEM on the local torus of the same radii (p0, approach, load). The odd x^2 y term of the true
    raceway shifts and skews the pressure in y but changes p0 and the approach only to second order (C10b
    physics-reviewer; slippy-expert measured +0.184 / +0.176 % p0 error, +0.958 % approach for both)."""
    (true,) = _6210_contacts(alpha=math.radians(40.0), races=("inner",))
    torus = _contact(*(tuple(v * MM for v in b.r) for b in (true.geometry.body1, true.geometry.body2)), 1000.0)
    res, ref = _bem(true, tmp_path / "true"), _bem(torus, tmp_path / "torus")
    assert abs(res.err_p0) <= 0.01 and all(abs(e) <= 0.03 for e in (res.err_a, res.err_b, res.err_delta))
    assert res.converged and res.load_ok and res.edge_clear
    for key in ("p0", "delta", "load"):
        assert getattr(res, key) == pytest.approx(getattr(ref, key), rel=1e-3)
    rec = res.record()
    assert (rec["body1_class"], rec["body2_class"]) == ("SweptCircleBody", "BallRaceway")


def test_bem_of_an_angular_contact(tmp_path):
    """25 deg bearing, Fr = Fa = 5 kN, most loaded ball, inner (a/r_g 0.27): every check on the default grid; a is
    about 2.2 % below Hertz, a physical conformity effect (the y^4 term of sphere and groove; slippy-expert C10c:
    -2.18 %, falling as a^2 with the load), within the 3 % of rtol_reference."""
    bearing = _angular()
    result = ISO16281BallSolver().solve_contact(bearing, Fr_xz=5000.0, Fr_xy=0.0, Fa=5000.0, delta_r_init=0.0,
                                                delta_a_init=0.0, psi=0.0, phi_Fr=0.0)
    (c,) = bearing_contacts(bearing, result, elements="max", races=("inner",))
    res = _bem(c, tmp_path)
    assert _all_checks(res) and abs(res.err_p0) <= 0.01 and -0.03 <= res.err_a <= -0.015


@pytest.mark.parametrize("make", ["inner_6210", "tori"])
def test_bem_of_a_point_contact_on_the_spatial_kernel(make, inner_6210, tmp_path):
    """The spatial (Boussinesq) kernel has no images, so the approach does not depend on the domain: p0 within
    1 %, b, a and the approach within 3 % of Hertz."""
    c = inner_6210 if make == "inner_6210" else _tori()
    res = _bem(c, tmp_path, use_frequency_domain=False)
    assert abs(res.err_p0) <= 0.01
    for err in (res.err_b, res.err_a, res.err_delta):
        assert abs(err) <= 0.03
    assert _all_checks(res) and not res.use_frequency_domain


def test_bem_of_a_roller_line_contact(roller_10, tmp_path):
    """Roller 10 x 10 on Dpw 70, Q 1000 N inner (periodic strip): p0 within 1 %, b within 3 % of Hertz."""
    res = _bem(bearing_contacts(roller_10, load=1000.0, races=("inner",))[0], tmp_path)
    assert abs(res.err_p0) <= 0.01 and abs(res.err_b) <= 0.03 and _all_checks(res)
    assert math.isnan(res.delta) and res.a == math.inf and res.period == res.grid.length_y_m
    assert res.load_applied == pytest.approx(1e5 * res.period, rel=1e-12)


def test_bem_of_the_fzg_h501_tooth_contact(h501_C, tmp_path):
    """FZG H501 at C (gear_contacts of AxisForge flanks, the two involute flanks, BR2 section 6): p0 within
    1 %, b within 3 % of Hertz."""
    res = _bem(h501_C, tmp_path)
    assert abs(res.err_p0) <= 0.01 and abs(res.err_b) <= 0.03 and _all_checks(res)


def test_bem_of_a_turned_point_contact(tmp_path):
    """Two tori at 0.3 rad: the measured b along psi and a across it, p0 and the approach against Hertz (default
    kernel and span_y; see the 6210 test for the approach)."""
    res = _bem(_tori(), tmp_path)
    assert abs(res.err_p0) <= 0.01
    for err in (res.err_b, res.err_a, res.err_delta):
        assert abs(err) <= 0.03
    assert _all_checks(res)


@pytest.mark.parametrize("angle", [0.3, -1.2, 0.8])
def test_measure_on_the_hertz_field_along_psi(angle):
    """Closed form: the measurement on the exact Hertz pressure of two tori turned by ``angle`` (psi != 0,
    b/h >= 10) gives p0, b along psi and a across it within 1 %."""
    c = _contact(_T1, _T2, 100.0, angle=angle)
    hz = hertz(c.geometry, c.load, c.materials)
    grid = Grid.around(c.geometry, hz)
    assert hz.b_m / grid.h >= 10 and c.geometry.psi != 0.0
    p0, b, a, _ = _measure(pressure_field(hz, hz.psi, grid.X, grid.Y), grid.h, c.geometry.psi, False)
    assert p0 == pytest.approx(hz.p0_Pa, rel=0.01) and b == pytest.approx(hz.b_m, rel=0.01)
    assert a == pytest.approx(hz.a_m, rel=0.01)


def test_short_domain_is_flagged(inner_6210, tmp_path):
    """span_x = 2 (half the default): margin_ok is False."""
    assert not _bem(inner_6210, tmp_path, span_x=2.0).margin_ok


def test_narrow_domain_is_flagged(inner_6210, tmp_path):
    """span_y = 0.8: the contact is cut across rolling, pressure on the boundary: edge_clear is False."""
    assert not _bem(inner_6210, tmp_path, span_y=0.8).edge_clear


def test_tight_reference_tolerance_is_flagged(inner_6210, tmp_path):
    assert not _bem(inner_6210, tmp_path, solve_kwargs={"rtol_reference": 1e-6}).within_reference


@pytest.mark.parametrize("use_frequency_domain", [True, False])
def test_interference_control_gives_back_the_load(use_frequency_domain, tmp_path):
    """C11 test 2: crossed cylinders at 45 deg (R 10 mm, 100 N, principal grid) solved by pk at Q, then by SlipPY's
    BCCG at the approach found (StaticStep(interference=...), _step_utils.py:437): the load found is Q within 1 %,
    p0 and b equal within 1 %, the control recorded, the Hertz reference at the found load. Measured (C11a): load
    100 N -> 99.99999998 N (frequency kernel), 100.00000002 N (spatial); p0 and b equal to 1e-9. pk and BCCG on the
    same operator: a self-consistency test, not of the kernel's accuracy; delta is the input echoed by SlipPY
    (_step_utils.py:442)."""
    kw = dict(angle="principal", use_frequency_domain=use_frequency_domain)
    c = _crossed(math.pi / 4)
    ref = _bem(c, tmp_path, **kw)
    res = _bem(c, tmp_path, solve_kwargs={"interference": ref.delta}, **kw)
    assert ref.load_control == "normal_load" and ref.load_found == pytest.approx(100.0, rel=1e-3)
    assert res.load_found == pytest.approx(100.0, rel=0.01)
    assert res.p0 == pytest.approx(ref.p0, rel=0.01) and res.b == pytest.approx(ref.b, rel=0.01)
    assert res.delta == ref.delta and res.converged and _all_checks(res)
    rec = res.record()
    assert (rec["load_control"], rec["interference_m"], rec["load_found_N"]) == ("interference", ref.delta,
                                                                                 res.load_found)
    assert math.isnan(rec["load_applied_N"]) and math.isnan(rec["err_load"]) and math.isnan(rec["mean_gap_m"])
    assert rec["Q_N"] == 100.0                                  # the contact's nominal load keeps its meaning
    assert res.hertz.p0_Pa == pytest.approx(hertz(c.geometry, res.load_found, c.materials).p0_Pa, rel=1e-12)
    assert res.err_p0 == pytest.approx(res.p0 / res.hertz.p0_Pa - 1.0, rel=1e-12)


def test_interference_control_of_a_line_contact(tmp_path):
    """C11 test 3: two parallel cylinders R 10 / 20 mm, 1e5 N/m. The approach of the pk solve (SlipPY's definition,
    the mean of gap0 + displacement over the loaded nodes, _step_utils.py:406) given back as interference: the load
    per unit length is load_found / period and the Hertz reference is at that load. Self-consistency on one grid: the
    approach of a line is a number of its grid and kernel (Johnson 1985, 4.2(c))."""
    c = _contact((10 * MM, math.inf), (20 * MM, math.inf), 1e5, line=True, label="line")
    ref = _bem(c, tmp_path)
    loaded = ref.p > 0
    approach = float(np.mean((ref.gap0 + ref.total_displacement_z)[loaded]))
    res = _bem(c, tmp_path, solve_kwargs={"interference": approach})
    w_found = res.load_found / res.period
    assert w_found == pytest.approx(1e5, rel=0.01) and res.load_control == "interference"
    assert res.hertz.p0_Pa == pytest.approx(hertz(c.geometry, w_found, c.materials).p0_Pa, rel=1e-12)
    assert res.hertz.b_m == pytest.approx(hertz(c.geometry, w_found, c.materials).b_m, rel=1e-12)
    assert abs(res.err_p0) <= 0.01 and abs(res.err_b) <= 0.03 and res.converged


def test_an_option_slippy_refuses_raises_slippys_error(inner_6210, tmp_path):
    """C11 test 4: mean_gap with method "pk" reaches SlipPY, which refuses it (StaticStep, static_step.py:143-145);
    the library adds no check of its own."""
    with pytest.raises(ValueError, match="pk and double methods don't support mean gap"):
        _bem(inner_6210, tmp_path, solve_kwargs={"mean_gap": 1e-6, "method": "pk"})


def test_bem_of_the_fzg_c40_gear_contact_at_C(c40_k9, tmp_path):
    """C12b test 5: C40 at C, K9, solved with pk: the two involute flanks give p0 and b of the two equivalent
    cylinders (the old ToothContact: same radii, load and grid) within 0.5 % (the prompt), here within 1e-4.
    Measured: p0 829.883 / 829.865 MPa, b 0.1223587 / 0.1223564 mm (+0.002 %, +0.002 %): the gap error of the flanks
    (+0.5 % at -b, -0.4 % at +b) is odd, so p0 and b change only at its second order (physics-reviewer C12b). Its
    sign shows in the pressure centroid: +9.5e-4 b, toward the smaller gap (+x), against 0 for the cylinders.
    Every check passes; the record carries the new fields."""
    *_, cs = c40_k9
    c = cs[2]
    radii = [tuple(v * MM for v in b.r) for b in (c.geometry.body1, c.geometry.body2)]
    cylinders = _contact(*radii, c.load, E=c.materials[0].E, nu=c.materials[0].nu, line=True, label="cyl_C")
    res, ref = _bem(c, tmp_path / "flank"), _bem(cylinders, tmp_path / "cyl")
    assert res.p0 == pytest.approx(ref.p0, rel=1e-4) and res.b == pytest.approx(ref.b, rel=1e-4)
    centroid = [(r.p[:, 0] * r.grid.X[:, 0]).sum() / r.p[:, 0].sum() / r.hertz.b_m for r in (res, ref)]
    assert 5e-4 < centroid[0] < 2e-3 and abs(centroid[1]) < 1e-9
    assert _all_checks(res)
    rec = res.record()
    assert (rec["contact"], rec["body1_class"], rec["body2_class"]) == ("CylindricalFamily", "InvoluteFlank",
                                                                        "InvoluteFlank")
    assert rec["entrainment_sign_x"] == -1 and math.isnan(rec["ue_m_per_s"]) and rec["hertz_reason"] == ""
    assert rec["d_end_tip_1_over_b_ref"] == pytest.approx(43.644, abs=5e-3)
    assert rec["d_end_tip_1_m"] == c.labels["d_end_tip_1_m"] and rec["zeta1"] == c.labels["zeta1"]


def test_bem_of_a_gear_contact_at_the_tip_edge(c40_k9, tmp_path):
    """C12b test 6: C40 at K9, a point past A by half the Hertz half-width at A along the path (d_end_tip_2 / b =
    0.30): it solves; the Hertz reference is not valid (the reason recorded) and the pressure peak lies on the side
    of the tip of gear 2 (-x). Measured: peak at x = -0.262 b (the tip at -0.301 b), p0 3.08 GPa against Hertz 0.87
    GPa (edge contact, mesh-dependent: 4.16 / 5.87 GPa at h/2, h/4 (slippy-expert C12b); every check of the solve
    passes, only hertz_valid says it, SB-70; no value asserted beyond the side)."""
    cc, pair, F_bn_N, cs = c40_k9
    A = cs[0]
    g_y = A.labels["g_y_mm"] + 0.5 * hertz(A.geometry, A.load, A.materials).b_m / MM
    (c,) = gear_contacts(pair, points={"A+": 2.0 * math.hypot(pair.T1C + g_y, pair.gear1.rb)},
                         driver=cc.DRIVER, F_bn_N=F_bn_N, E=cc.GEAR_E_MPA, nu=cc.GEAR_NU)
    res = _bem(c, tmp_path)
    rec = res.record()
    assert res.converged and not res.hertz_valid and "d_end_tip_2_over_b" in rec["hertz_reason"]
    assert rec["d_end_tip_2_over_b_ref"] < 1
    x_peak = res.grid.X[np.unravel_index(np.argmax(res.p), res.p.shape)]
    assert -c.labels["d_end_tip_2_m"] <= x_peak < 0


# ---- guards of the SlipPY globals (README section 7; added in G1, no test held them before) --------------------

def test_two_solves_in_one_process_have_distinct_slippy_names(inner_6210, tmp_path):
    """Pitfall G7: SlipPY model and material names are process-wide, so ``solve`` numbers them. Two solves of the
    same contact into one folder leave two sets of SlipPY files (``<label>_<n>.log``), not one overwritten."""
    _bem(inner_6210, tmp_path)
    _bem(inner_6210, tmp_path)
    stems = sorted(p.stem for p in tmp_path.glob("*.log"))
    assert len(stems) == 2 and stems[0] != stems[1] and all(s.startswith("6210_inner_") for s in stems)


def test_solve_restores_slippy_output_dir(inner_6210, tmp_path):
    """Pitfall G8: ``ContactModel(output_dir=)`` sets the global ``slippy.OUTPUT_DIR`` (R-088, R-511); ``solve``
    puts the caller's value back."""
    before = slippy.OUTPUT_DIR
    _bem(inner_6210, tmp_path)
    assert slippy.OUTPUT_DIR == before and str(before) != str(tmp_path)


# ---- Kinematics and the default contact angle (moved from the bridge tests, G5-3 and G5-9) -----------------------

def test_kinematics_data():
    """ue is the MEAN entrainment speed (u1 + u2)/2, vg = u1 - u2; data only, finite real numbers; with u1 and
    u2 given, the sum given as ue is refused (R-075)."""
    k = Kinematics(ue=(3.0 + 1.0) / 2, vg=3.0 - 1.0, u1=3.0, u2=1.0)
    assert (k.ue, k.vg, k.u1, k.u2) == (2.0, 2.0, 3.0, 1.0)
    assert Kinematics(ue=1.0, vg=0.0).u1 is None
    assert Kinematics(ue=np.float32(1.5), vg=np.float64(0.0)).ue == 1.5
    for bad in (dict(ue=math.nan, vg=0.0), dict(ue=1.0, vg=math.inf), dict(ue=1.0, vg=0.0, u1="1"),
                dict(ue=True, vg=0.0)):
        with pytest.raises(ValueError, match="finite real number"):
            Kinematics(**bad)
    with pytest.raises(ValueError, match="ue is the MEAN"):
        Kinematics(ue=3.0 + 1.0, vg=2.0, u1=3.0, u2=1.0)              # the sum given as ue
    with pytest.raises(ValueError, match="vg = u1 - u2"):
        Kinematics(ue=2.0, vg=-2.0, u1=3.0, u2=1.0)


def test_alpha_default_is_family_angle():
    """Without ``alpha`` the raceway is built at the family angle alpha_0 (G5-9: the library chooses the default)."""
    ball = _bearing(af_c.DeepGrooveBallFamily(), "locating", Dw=7.0, Dpw=31.0, Z=9, s=0.010)
    (a0,), (given,) = (bearing_contacts(ball, load=100.0, races=("outer",), **kw) for kw in ({}, {"alpha": ball.alpha_0}))
    assert given.geometry.body2.r == pytest.approx(a0.geometry.body2.r, rel=1e-12)
    assert a0.labels["alpha_rad"] == ball.alpha_0
