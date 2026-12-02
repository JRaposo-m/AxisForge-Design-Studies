"""The load, label and material reading of the elements (``l100_dry_contact/elements.py``).

Moved from ``tests/test_slippy_bridge.py`` (G5 of the no-bridge change, ruling G5-1) and ported: ``bearing_contacts`` and
``gear_contacts`` give :class:`ElementContact` objects (AxisForge geometry in mm, the load, the materials, the labels in
``labels``) in place of the bridge contact classes. The geometry itself is tested in AxisForge.
"""
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

af_c = pytest.importorskip("axisforge.core")

from axisforge.core.machine_elements.gears.cylindrical import CylindricalFamily  # noqa: E402
from axisforge.results import (BallBearingResult, BallLoadDistributionResult,  # noqa: E402
                               BearingAnalysisResult, RollerLoadDistributionResult)
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import (  # noqa: E402
    ISO16281BallSolver)
from axisforge.solvers.machine_elements.gears.contact import contact_inputs, load_sharing  # noqa: E402

from cases import ball_6210 as case_6210  # noqa: E402  (tests/ is on the pytest pythonpath)
from cases.contacts import MM, _angular, _bearing, _gear_pair, _point, _TEST_STEEL, fzg_c40, fzg_h501  # noqa: E402, F401
from studies.methods.l100_dry_contact import (ElementContact, bearing_contacts, contact_of,  # noqa: E402
                                              gear_contacts, hertz)


@pytest.fixture(scope="module")
def ball():
    return _bearing(af_c.DeepGrooveBallFamily(), "locating", Dw=7.0, Dpw=31.0, Z=9, s=0.010)


@pytest.fixture(params=[0.0, 0.015])
def ball_6210(request):
    """The 6210-like ball bearing of ``tests/cases/ball_6210`` at radial clearance s = 0 (alpha_0 = 0) and s = 0.015 mm
    (alpha_0 = 9.86 deg)."""
    return case_6210.build_bearing(request.param)


@pytest.fixture(scope="module")
def roller():
    return _bearing(af_c.CylindricalRollerFamily(), "non-locating",
                    Dwe=5.0, Lwe=5.0, Dpw=31.0, Z=14, n_s=50, s=0.010)


@pytest.fixture(scope="module")
def ball_row():
    Z = 9
    Q = np.array([300.0, 200.0, 50.0, 0.0, 0.0, 0.0, 0.0, 50.0, 200.0])
    return BallLoadDistributionResult(phi_j=np.linspace(0, 2 * np.pi, Z, endpoint=False), delta_j=np.zeros(Z),
                                      alpha_j=np.full(Z, 0.2), Q_j=Q, Fr_row=0.0, Fa_row=0.0, Mz=0.0)


@pytest.fixture(scope="module")
def roller_row():
    Z, n_s = 14, 50
    q = np.zeros((Z, n_s))
    q[0], q[1] = 10.0, 4.0
    return RollerLoadDistributionResult(phi_j=np.linspace(0, 2 * np.pi, Z, endpoint=False), delta_j=np.zeros(Z),
                                        alpha_j=np.zeros(Z), Q_j=q.sum(axis=1), Fr_row=0.0, Fa_row=0.0, Mz=0.0,
                                        x_k=np.linspace(-2.45, 2.45, n_s), psi_j=np.zeros(Z),
                                        delta_jk=np.zeros((Z, n_s)), q_jk=q)


@pytest.fixture(scope="module")
def ball_result(ball_row):
    """Single-row AxisForge ``BallBearingResult`` of the ``ball`` fixture (label "b"), converged."""
    return BallBearingResult.single(ball_row, label="b", delta_r=0.0, delta_a=0.0, psi=0.0, phi_Fr=0.5,
                                    Fr_xz=0.0, Fr_xy=0.0, Fa=0.0, n_iter=1, residual=0.0, ok=True)


def _key(c):
    """Everything a contact holds, for comparing two lists of contacts."""
    return (c.label, c.load, c.geometry.body1.r, c.geometry.body2.r, c.materials, tuple(c.labels.items()))


def _solver_contact_point(bearing, race, alpha):
    """Contact-point radius [mm] rebuilt from the solver's stored ``Ri`` and ``A`` at the operating angle ``alpha``
    (the solver itself computes no contact point): the inner groove centre at ``Ri`` (ISO/TS 16281 4.2.2 Eq. (14)),
    the outer one ``A cos(alpha_0)`` closer to the axis (the radial part of the centre distance A, Eq. (13), at zero
    displacement: U_j of Eq. (15)), each fixed in its ring and measured from that ring's axis; the contact point
    ri / re from the centre along the normal at ``alpha``. Untilted results only (psi = 0, SB-53)."""
    if race == "inner":
        return bearing.Ri - bearing.ri * math.cos(alpha)
    return bearing.Ri - bearing.A * math.cos(bearing.alpha_0) + bearing.re * math.cos(alpha)


# ---- the contact object ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("load", [0.0, -1.0, math.nan, math.inf])
def test_element_contact_refuses_a_load_that_is_not_positive_and_finite(load):
    """The one load check of the library (it was ``Contact.__init__`` in the bridge)."""
    c = contact_of(5 * MM, math.inf, 1.0, E=210e9, nu=0.3)
    with pytest.raises(ValueError, match="load must be positive and finite"):
        ElementContact(geometry=c.geometry, load=load, materials=c.materials)


# ---- bearings: AxisForge bearing + result -> contacts ---------------------------------------------------------

def test_ball_contacts_from_result(ball, ball_row):
    cs = bearing_contacts(ball, ball_row, races=("inner", "outer"), elements="loaded")
    assert len(cs) == 2 * 5                                         # 5 loaded balls x 2 races
    c0 = cs[0]
    assert isinstance(c0, ElementContact) and c0.label == "b_inner_e0"
    lab = c0.labels
    assert (lab["race"], lab["alpha_rad"], lab["row"], lab["j"], lab["phi_rad"], lab["phi_global_rad"]) == (
        "inner", 0.2, 0, 0, 0.0, None)
    assert c0.load == 300.0
    (by_hand,) = bearing_contacts(ball, load=300.0, alpha=0.2, races=("inner",))
    assert c0.geometry.body2.r == by_hand.geometry.body2.r
    assert bearing_contacts(ball, ball_row, elements="max", races=("outer",))[0].labels["j"] == 0


def test_contacts_of_a_real_iso16281_solve(ball_6210):
    """Solver -> library on a solved bearing: both raceways of an element carry its Q_j and alpha_j.

    AxisForge has no centrifugal term, so the inner and the outer contact of a ball share the load
    and the operating angle; they differ only in the raceway radii. The combined load of the
    case (radial + axial), so that alpha_j differs from element to element and from alpha_0.
    """
    load = case_6210.LOADS["combined"]                                 # [N]
    result = ISO16281BallSolver().solve_contact(ball_6210, Fr_xz=load["Fr"], Fr_xy=0.0, Fa=load["Fa"],
                                                delta_r_init=0.0, delta_a_init=0.0, psi=0.0, phi_Fr=0.0)
    assert result.ok
    row = result.rows[0]
    loaded = np.flatnonzero(row.Q_j > 0.0)
    cs = bearing_contacts(ball_6210, result)
    assert len(loaded) > 0 and len(cs) == 2 * len(loaded)
    assert not np.allclose(row.alpha_j[loaded], ball_6210.alpha_0, rtol=0.01)
    for j, inner, outer in zip(loaded, cs[0::2], cs[1::2]):
        for race, c in (("inner", inner), ("outer", outer)):
            assert (c.labels["race"], c.labels["j"]) == (race, j)
            assert c.load == row.Q_j[j] and c.labels["alpha_rad"] == row.alpha_j[j]
        # curvature sum at the operating angle, Eq. (5)-(6) form: (1/Dw)(4 - 1/f) + sign cos(alpha_j)/R_P, inner +,
        # outer -, R_P from the solver's groove centres (SB-41); it reduces to Eq. (5)-(6) at alpha_0, where
        # 2 g/(Dw (1 -/+ g)) = cos(alpha)/R_P with the ball centre on the pitch circle
        for sign, c in ((+1.0, inner), (-1.0, outer)):
            R_P = _solver_contact_point(ball_6210, c.labels["race"], row.alpha_j[j])                  # [mm]
            iso = (4.0 - 1.0 / 0.52) / (ball_6210.Dw * MM) + sign * math.cos(row.alpha_j[j]) / (R_P * MM)   # [1/m]
            g = c.geometry                                                                            # [1/mm]
            assert (g.kappa_max + g.kappa_min) / MM == pytest.approx(iso, rel=1e-12)


def test_phi_is_wrapped_as_the_axisforge_element_record(ball, ball_result):
    """``phi_rad`` is AxisForge's own element record value: local angle wrapped to [-pi, pi)."""
    from axisforge.outputs.solvers.bearings.load_distribution.load_distribution_results import element_records
    by_j = {e["j"]: e["phi_rad"] for e in element_records(ball_result)}
    cs = bearing_contacts(ball, ball_result, races=("inner",))
    assert any(ball_result.rows[0].phi_j[c.labels["j"]] >= math.pi for c in cs)                    # some angles do wrap
    for c in cs:
        assert -math.pi <= c.labels["phi_rad"] < math.pi and c.labels["phi_rad"] == by_j[c.labels["j"]]


def test_roller_laminae_from_result(roller, roller_row):
    whole = bearing_contacts(roller, roller_row, races=("inner",))
    assert [c.load for c in whole] == pytest.approx([500.0 / 5e-3, 200.0 / 5e-3])          # Q_j / Lwe
    lam = bearing_contacts(roller, roller_row, races=("inner",), laminae=True, elements=[1])
    assert len(lam) == 50 and lam[0].load == pytest.approx(4.0 / 0.1e-3)                    # q_jk / (Lwe/n_s)
    assert lam[3].labels["k"] == 3 and lam[0].geometry.line and lam[3].label == "b_inner_e1_l3"
    assert lam[3].labels["x_mm"] == pytest.approx(roller_row.x_k[3])
    assert whole[0].labels["k"] is None and whole[0].labels["x_mm"] is None


def test_listed_unloaded_element_is_skipped_and_row_checked(ball, ball_row):
    assert [c.labels["j"] for c in bearing_contacts(ball, ball_row, races=("inner",), elements=[0, 4])] == [0]
    with pytest.raises(ValueError, match="row applies"):
        bearing_contacts(ball, ball_row, row=1)


def test_bearing_result_gives_global_angle(ball, ball_result):
    c = bearing_contacts(ball, ball_result, races=("inner",), elements="max")[0]
    assert c.labels["phi_global_rad"] == pytest.approx(ball_result.phi_j_global(0)[0])
    assert bearing_contacts(ball, ball_result.rows[0], races=("inner",))[0].labels["phi_global_rad"] is None


def test_analysis_result_of_the_solver_is_accepted(ball, ball_result):
    """``SolverBase.solve`` returns a ``BearingAnalysisResult`` per label; the library reads its load distribution."""
    analysis = BearingAnalysisResult(label="b", load_distribution=ball_result)
    assert [_key(c) for c in bearing_contacts(ball, analysis)] == [_key(c) for c in bearing_contacts(ball, ball_result)]


@pytest.mark.parametrize("call, match", [
    (lambda ball, res: bearing_contacts(ball, replace(res, ok=False, residual=12.0)), "not converged"),
    (lambda ball, res: bearing_contacts(ball, replace(res, label="other")), "not of bearing"),
    (lambda ball, res: bearing_contacts(ball, res, alpha=0.1), "alpha applies to load= only"),
    (lambda ball, res: bearing_contacts(ball, res, load=1.0), "give either result"),
    (lambda ball, res: bearing_contacts(ball), "give either result"),
    (lambda ball, res: bearing_contacts(ball, load=1.0, row=1), "row applies to result= only"),
    (lambda ball, res: bearing_contacts(
        ball, replace(res, rows=(replace(res.rows[0], Q_j=0.0 * res.rows[0].Q_j),)), elements="max"),
     "no loaded element"),
    (lambda ball, res: bearing_contacts(ball, replace(res.rows[0], Q_j=0.0 * res.rows[0].Q_j)), "no loaded element"),
])
def test_bearing_contacts_refuses(ball, ball_result, call, match):
    with pytest.raises(ValueError, match=match):
        call(ball, ball_result)


def test_roller_refuses_alpha_laminae_without_result_and_two_rows(roller):
    with pytest.raises(ValueError, match="alpha has no effect"):
        bearing_contacts(roller, load=100.0, alpha=0.1)
    with pytest.raises(ValueError, match="laminae applies to"):
        bearing_contacts(roller, load=100.0, laminae=True)
    two_rows = _bearing(af_c.CylindricalRollerFamily(), "non-locating", Dwe=5.0, Lwe=5.0, Dpw=31.0, Z=14, n_s=50,
                        s=0.010, i=2)
    with pytest.raises(NotImplementedError, match="2-row bearing"):
        bearing_contacts(two_rows, load=100.0)


def test_row_of_the_other_kind_is_refused(ball, roller_row):
    with pytest.raises(ValueError, match="line contact row, DeepGrooveBallFamily a point contact"):
        bearing_contacts(ball, roller_row)


def test_deep_groove_refuses_two_rows_and_bad_indices(ball, ball_result):
    """AxisForge's ISO solver returns one row of Z balls for i = 2 (Q_j of both rows): refused. A row or an element
    index outside the result is named."""
    two_rows = _bearing(af_c.DeepGrooveBallFamily(), "locating", Dw=7.0, Dpw=31.0, Z=9, s=0.010, i=2)
    with pytest.raises(NotImplementedError, match="2-row bearing"):
        bearing_contacts(two_rows, load=100.0)
    with pytest.raises(ValueError, match="row 1 is not a row of result"):
        bearing_contacts(ball, ball_result, row=1)
    with pytest.raises(ValueError, match=r"must be indices in \[0, 9\)"):
        bearing_contacts(ball, ball_result, elements=[-1])


def test_angular_contacts_of_a_real_iso16281_solve():
    """Fr = Fa = 5 kN on the 25 deg bearing: alpha_j of the most loaded ball 27.49 deg; curvature sum of ISO/TS
    16281 4.2.1 Eq. (5)-(6) form, (1/Dw)(4 - 1/f) + sign cos(alpha_j)/R_P, at alpha_j (R-019; the standard uses the
    nominal angle), inner +, outer -, R_P from the solver's groove centres (SB-41); it reduces to Eq. (5)-(6) at
    alpha_0, where 2 g/(Dw (1 -/+ g)) of the standard is cos(alpha)/R_P with the ball centre on the pitch circle."""
    bearing = _angular()
    result = ISO16281BallSolver().solve_contact(bearing, Fr_xz=5000.0, Fr_xy=0.0, Fa=5000.0, delta_r_init=0.0,
                                                delta_a_init=0.0, psi=0.0, phi_Fr=0.0)
    assert result.ok
    inner, outer = bearing_contacts(bearing, result, elements="max")
    assert math.degrees(inner.labels["alpha_rad"]) == pytest.approx(27.489, abs=0.001) and inner.load == outer.load
    for sign, c in ((+1.0, inner), (-1.0, outer)):
        alpha, race = c.labels["alpha_rad"], c.labels["race"]
        R_P = _solver_contact_point(bearing, race, alpha)                                          # [mm]
        iso = (4.0 - 1.0 / 0.52) / (bearing.Dw * MM) + sign * math.cos(alpha) / (R_P * MM)         # [1/m]
        g = c.geometry
        assert (g.kappa_max + g.kappa_min) / MM == pytest.approx(iso, rel=1e-12)
        assert c.label == f"b_{race}_e{c.labels['j']}"


@pytest.mark.parametrize("Fa", [0.0, -5000.0])
def test_angular_contact_on_the_relieved_side_is_refused(Fa):
    """AxisForge solves the symmetric groove: Fa = 0 gives alpha_j = 0, Fa = -5 kN the mirror alpha_j = -27.49 deg,
    both ok = True (C10c reviews). A single-row angular contact bearing carries neither (OPEN SB-45); also a given
    alpha of the other sign."""
    bearing = _angular()
    result = ISO16281BallSolver().solve_contact(bearing, Fr_xz=5000.0, Fr_xy=0.0, Fa=Fa, delta_r_init=0.0,
                                                delta_a_init=0.0, psi=0.0, phi_Fr=0.0)
    assert result.ok and np.all(result.rows[0].alpha_j[result.rows[0].Q_j > 0] <= 1e-12)
    with pytest.raises(ValueError, match="relieved side"):
        bearing_contacts(bearing, result)
    with pytest.raises(ValueError, match="relieved side"):
        bearing_contacts(bearing, load=100.0, alpha=-bearing.alpha_0)


def test_angular_contact_refuses_two_rows():
    with pytest.raises(NotImplementedError, match="2-row bearing"):
        bearing_contacts(_angular(i=2), load=100.0)


def test_bearing_without_elastic_constants_names_them():
    bare = _bearing(af_c.DeepGrooveBallFamily(), "locating", contact=False, Dw=7.0, Dpw=31.0, Z=9, s=0.010)
    with pytest.raises(ValueError, match="contact=ContactAnalysis.ISO16281 and e1, e2, nu1, nu2"):
        bearing_contacts(bare, load=100.0)


# ---- gears: AxisForge cylindrical pair + load -> contacts (C12b) ------------------------------------------------

@pytest.mark.parametrize("driver", ["gear1", "gear2"])
@pytest.mark.parametrize("which", ["H501", "internal"])
def test_gear_contacts_agree_with_contact_inputs(fzg_h501, driver, which):
    """At each step of AxisForge ``contact_inputs`` (9 steps A..E for the driver), dy1 = 2 sqrt((T1C + g_y)^2
    + rb1^2) gives the same rho1_n, rho2_n and w through ``pair_values_at`` and ``load_sharing``: no hidden
    'pinion = gear 1' assumption in AxisForge. FZG H501 (helical) and an internal spur pair 24/-60."""
    cc, pair, F_bn_N = fzg_h501
    material = dict(E=cc.GEAR_E_MPA, nu=cc.GEAR_NU)
    if which == "internal":
        pair, material = _gear_pair(z2=-60), {}
    inputs = contact_inputs(pair, driver, 1500.0, F_bn_N, n_points=9)
    dy1 = 2.0 * np.sqrt((pair.T1C + inputs["g_y_mm"]) ** 2 + pair.gear1.rb ** 2)
    cs = gear_contacts(pair, points=list(dy1), driver=driver, F_bn_N=F_bn_N, **material)
    np.testing.assert_allclose([c.geometry.body1.r[0] for c in cs], inputs["rho1_n_mm"], rtol=1e-9)
    np.testing.assert_allclose([c.geometry.body2.r[0] for c in cs], inputs["rho2_n_mm"], rtol=1e-9)
    np.testing.assert_allclose([c.load * MM for c in cs], inputs["w_N_per_mm"], rtol=1e-9)
    np.testing.assert_allclose([c.labels["g_y_mm"] for c in cs], inputs["g_y_mm"], rtol=1e-9, atol=1e-12)
    assert [c.labels["n_pairs"] for c in cs] == [int(n) for n in inputs["n_pairs"]]


def test_internal_pair_contact_loads_and_labels():
    """C12b test 7 (the geometry half is in AxisForge): internal spur pair z 24/-60, mn 2 mm along the path; the ring
    flank is concave and the load and labels are the library's: z2, the five labels A..E, Hertz solves at every point."""
    pair = _gear_pair(z2=-60)
    cs = gear_contacts(pair, driver="gear1", F_bn_N=1000.0)
    for c in cs:
        assert c.labels["z2"] == -60 and math.isfinite(hertz(c.geometry, c.load, c.materials).p0_Pa)
    assert [c.label for c in cs] == ["internal_A", "internal_B", "internal_C", "internal_D", "internal_E"]
    assert cs[0].labels["d_end_tip_2_m"] == pytest.approx(0.0, abs=1e-12)        # A: on the inner tip circle of the ring


def test_helical_contact_values(fzg_h501):
    """C12b test 8: H501 at its five points with n1 1500 rpm: rho_n = rho_t / cos(beta_b) for both flanks, share,
    l, l_sum and n_pairs from load_sharing, zeta1, zeta2, Kg and the kinematics from pair_values_at (one call; the
    speeds equal surface_speeds at g_y)."""
    cc, pair, F_bn_N = fzg_h501
    cs = gear_contacts(pair, driver="gear1", F_bn_N=F_bn_N, n1_rpm=1500.0, E=cc.GEAR_E_MPA, nu=cc.GEAR_NU)
    g_y = np.array([c.labels["g_y_mm"] for c in cs])
    sharing, speeds = load_sharing(pair, g_y), CylindricalFamily.surface_speeds(pair, g_y, 1500.0)
    values = CylindricalFamily.pair_values_at(pair, [c.labels["dy1_mm"] for c in cs])
    cos_betab = math.cos(pair.gear1.betab)
    for i, c in enumerate(cs):
        lab = c.labels
        assert lab["beta_b_rad"] == pair.gear1.betab and c.geometry.body2.beta_b == pair.gear1.betab
        for body in (c.geometry.body1, c.geometry.body2):
            assert body.r[0] == pytest.approx(body.rho_t / cos_betab, rel=1e-15)
        assert (lab["share"], lab["l_mm"], lab["l_sum_mm"], lab["n_pairs"]) == (
            sharing["share"][i], sharing["l_mm"][i], sharing["l_sum_mm"][i], sharing["n_pairs"][i])
        assert (lab["zeta1"], lab["zeta2"], lab["Kg"]) == (values["zeta1"][i], values["zeta2"][i], values["Kg"][i])
        k = lab["kinematics"]
        for name in ("ue", "vg", "u1", "u2"):
            assert getattr(k, name) == pytest.approx(float(speeds[f"{name}_m_per_s"][i]), rel=1e-12)
    assert gear_contacts(pair, driver="gear1", F_bn_N=F_bn_N, E=cc.GEAR_E_MPA,
                         nu=cc.GEAR_NU)[0].labels["kinematics"] is None


def test_given_load_mode():
    """C12b test 9: load = w [N/m] given: one contact per point, each with that load; share, l, l_sum and n_pairs
    nan."""
    pair = _gear_pair()
    cs = gear_contacts(pair, driver="gear2", load=2.5e5)
    assert [c.labels["point"] for c in cs] == list("ABCDE") and all(c.load == 2.5e5 for c in cs)
    assert all(math.isnan(c.labels[k]) for c in cs for k in ("share", "l_mm", "l_sum_mm", "n_pairs"))


def test_gear_material_source_and_default_labels():
    """E, nu from the AxisForge material (the contact names the material_id); a scalar or sequence dy1 gets the
    label ``dy1=<value>``; ``label`` replaces the prefix."""
    pair = _gear_pair()
    d = _point(gear_contacts(pair, driver="gear1", load=1e5), "C").labels["dy1_mm"]
    (c,) = gear_contacts(pair, points=[d], driver="gear1", F_bn_N=1000.0)
    assert (c.labels["material1"], c.labels["material2"], c.materials[0].E) == (_TEST_STEEL, _TEST_STEEL, 206000.0e6)
    assert c.labels["point"] == f"dy1={d:.6g}" and c.label == f"gear_dy1={d:.6g}"
    assert gear_contacts(pair, points={"C": d}, driver="gear1", load=1e5, label="run7")[0].label == "run7_C"
    for material_id, recorded in (("", "given"), ("typo_steel", "given:typo_steel")):
        (c,) = gear_contacts(_gear_pair(material_id), points=[d], driver="gear1", F_bn_N=1000.0,
                             E=(206000.0, 210000.0), nu=(0.3, 0.29))
        assert (c.labels["material1"], c.labels["material2"], c.materials[1].E, c.materials[1].nu) == (
            recorded, recorded, 210000.0e6, 0.29)


@pytest.mark.parametrize("change, match", [
    ("off_path_low", "off the path"),
    ("off_path_high", "off the path"),
    ("driver", "driver must be"),
    ("colon", "no ':'"),
    ("F_bn", "F_bn_N must be positive"),
    ("both_loads", "give either F_bn_N or load"),
    ("no_load", "give either F_bn_N or load"),
    ("points", "points must be 'path'"),
    ("material_given", "has material_id"),
    ("material_missing", "has no AxisForge material"),
    ("material_format", "must be"),
])
def test_gear_contacts_refuses(change, match):
    pair = _gear_pair("" if change in ("material_missing", "material_format") else _TEST_STEEL)
    d = {c.labels["point"]: c.labels["dy1_mm"] for c in gear_contacts(_gear_pair(), driver="gear1", load=1e5)}
    kwargs = dict(points=[d["C"]], F_bn_N=1000.0, driver="gear1")
    kwargs.update({"off_path_low": dict(points=[d["A"] * (1 - 1e-6)]), "off_path_high": dict(points=[d["E"] * (1 + 1e-6)]),
                   "driver": dict(driver="pinion"), "colon": dict(points={"t:1": d["C"]}),
                   "F_bn": dict(F_bn_N=0.0), "both_loads": dict(load=1e5), "no_load": dict(F_bn_N=None),
                   "points": dict(points="A..E"), "material_given": dict(E=(206000.0, None), nu=(0.3, None)),
                   "material_format": dict(E=206000.0, nu=(0.3, 0.3))}.get(change, {}))
    with pytest.raises(ValueError, match=match):
        gear_contacts(pair, **kwargs)


def test_gear_contacts_refuses_another_family():
    """As the bearings: the exact AxisForge family, a stand-in pair of another family is refused."""
    pair = SimpleNamespace(family=SimpleNamespace(), label="other")
    with pytest.raises(TypeError, match="takes a CylindricalFamily pair"):
        gear_contacts(pair, driver="gear1", load=1e5)


def test_bearing_contacts_refuses_another_family():
    """A bearing family the library has no element contact for (thrust, self-aligning, multi-row) is refused by name."""
    bearing = SimpleNamespace(family=SimpleNamespace(), label="other", designation=None)
    with pytest.raises(TypeError, match="takes a deep groove"):
        bearing_contacts(bearing, load=1.0)


# ---- FZG C40 load ratios (Hertz of the library contacts) -------------------------------------------------------

def _fzg_p_H_MPa(cc, pair, stage, points):
    """Hertz p_H [MPa] of C40 at ``points`` for FZG ``stage``: wheel torque (R-124), the case's driver. "B+" is
    the one-sided point DELTA_S_MM past B toward D (single contact for a spur pair)."""
    z1, z2 = pair.gear1.z, pair.gear2.z
    F_bn_N = cc.FAMILY.mesh_forces(pair, cc.WHEEL_TORQUE_NM[stage] * z1 / z2, rot1=+1).F_bn_N
    g = CylindricalFamily.path_points(pair, cc.DRIVER)
    g["B+"] = g["B"] + math.copysign(cc.DELTA_S_MM, g["E"] - g["A"])        # past B in the direction of travel
    dy1 = {k: 2.0 * math.hypot(pair.T1C + g[k], pair.gear1.rb) for k in points}
    contacts = gear_contacts(pair, points=dy1, driver=cc.DRIVER, F_bn_N=F_bn_N, E=cc.GEAR_E_MPA, nu=cc.GEAR_NU)
    # the Hertz pressure of the flank radii at the point (valid or not: at A the flank of gear 2 ends there)
    return [hertz(c.geometry, c.load, c.materials).p0_Pa / 1e6 for c in contacts]                              # Pa -> MPa


def test_fzg_ph_load_ratios(fzg_c40):
    """V-GEAR-04 criterion P1: p_H(K7)/p_H(K5) = 685/498 = 1.3755, p_H(K9)/p_H(K5) = 874/498 = 1.7550, +-0.2 %.

    Martins2015 Table 4 (``fzg_geometry_ph`` CSV L174, L184, L194). Hertz p_H grows as the square root of the
    load whatever E and the point, so the ratio checks the stage torques and p ~ sqrt(w) only; 0.2 % is the
    rounding of the printed integers (0.5/498 + 0.5/685 = 0.17 %).
    """
    cc, pair = fzg_c40
    points = ["A", "B+", "C"]
    p5, p7, p9 = (_fzg_p_H_MPa(cc, pair, stage, points) for stage in ("K5", "K7", "K9"))
    for a, b, c in zip(p5, p7, p9):
        assert b / a == pytest.approx(685.0 / 498.0, rel=2e-3)
        assert c / a == pytest.approx(874.0 / 498.0, rel=2e-3)


@pytest.mark.xfail(strict=False, reason="Q-09 / R-117 not ruled")
def test_hypothesis_R117_ph_at_A_half_load(fzg_c40):
    """Hypothesis R-117, not a pass criterion; the tolerance depends on E (R-118).

    FEUP's p_H 498 MPa at K5 (Martins2015 Table 4, ``fzg_geometry_ph`` CSV L174) does not state its point. The
    hypothesis: it is the Hertz pressure at A, where two tooth pairs share the load (share 0.5), with the
    pinion driving (GL-30). E 206 GPa, nu 0.3 and the wheel d_a 118.54 (CSV L110, AxisForge from x) are
    assumed; 210 GPa would give about +0.8 %.
    """
    cc, pair = fzg_c40
    (p_A,) = _fzg_p_H_MPa(cc, pair, "K5", ["A"])
    assert p_A == pytest.approx(498.0, rel=0.01)
