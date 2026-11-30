"""r003 criteria H1-H6 (gear loss factor H_V) and G1-G8 (SDP-SI / KHK worked pairs, internal pairs), README
section 6.2. "Half a unit" = half a unit of the last printed digit of the printed value; tolerances from the plan
(refs_p1_plan items 3-4, decisions D3, D12). RECORD tests record computed and printed values with
``record_property`` and assert only the computed value (a regression), never the agreement."""
import csv
import math
from pathlib import Path

import pytest

from studies.references.r_analytical.r000_axisforge.r003_involute import (
    gear_loss_factor, internal_interference_limits, inv, pair_geometry, tip_diameter)

PUBLISHED = Path(__file__).resolve().parents[1] / "published"


def _rows(name):
    with (PUBLISHED / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


HV, PAIRS = _rows("hv_fernandes2015b_t2_iso14179_2_t10.csv"), _rows("sdpsi2026_khk2025_pairs.csv")
T1 = _rows("fernandes2015b_t1_martins2015_t3_t4.csv")


def _printed(rows, case, quantity):
    """The printed strings of one row, split at ';' (a leading number only: '0.810 (eps_v1)' -> '0.810')."""
    out = [r["value"] for r in rows if r["case"] == case and r["quantity"] == quantity]
    assert len(out) == 1, (case, quantity, out)
    return [v.split()[0] for v in out[0].split(";")]


def _half_unit(printed: str) -> float:
    s = printed.strip().lstrip("+-")
    return 0.5 * 10.0 ** -(len(s.split(".")[1]) if "." in s else 0)


def _judge(computed, printed: str):
    assert abs(computed - float(printed)) <= _half_unit(printed), (computed, printed)


# ---- H: gear loss factor --------------------------------------------------------------------------------------------

def _fernandes(gear, d_a2=None):
    """A pair of Fernandes 2015b Table 1 with its printed tips (wheel tip overridable: C40 115.54 / 118.54)."""
    f = lambda sym, member=None: float(next(                                                   # noqa: E731
        r["value"] for r in T1 if r["source_key"] == "Fernandes2015b" and r["symbol"] == sym
        and f"gear={gear}" in r["condition"] and (member is None or member in r["condition"])))
    p, w = "pinion", "gear (wheel)"
    return pair_geometry(int(f("z", p)), int(f("z", w)), f("m"), f("α"), f("β"), f("x_z", p), f("x_z", w), f("b"),
                         d_a1=f("d_a", p), d_a2=f("d_a", w) if d_a2 is None else d_a2)


def _eps12(g):
    """Addendum contact ratios of pinion (C..E) and wheel (A..C) along the line of action [-]."""
    return (g.T1E - g.T1C) / g.p_bt, (g.T1C - g.T1A) / g.p_bt


def _hv(g):
    e1, e2 = _eps12(g)
    return gear_loss_factor(z1=g.z1, u=g.z2 / g.z1, beta_b_rad=g.beta_b_rad, eps_1=e1, eps_2=e2)


def _t2(gear):
    """Fernandes Table 2, Ohlendorf column (the first of three)."""
    return _printed(HV, f"Fernandes2015b Table 2 {gear}", "H_V Ohlendorf; Author (numerical); KissSoft")[0]


def test_H1_hv_h501():
    """H1: Michaelis Eq. (5) on H501 with its printed tips against Fernandes Table 2, 0.1639, half a unit."""
    _judge(_hv(_fernandes("H501")), _t2("H501"))


def test_H2_record_hv_h951(record_property):
    """H2 RECORD (D3): H951 0.073957 vs printed 0.0739 (0.57 of a unit; tip rounding a candidate cause)."""
    hv = _hv(_fernandes("H951"))
    record_property("H_V_computed", hv)
    record_property("H_V_printed", _t2("H951"))
    assert hv == pytest.approx(0.073957, abs=5e-7)


def test_H3_record_hv_c40(record_property):
    """H3 RECORD (R2-12): C40 with Martins' wheel tip 118.54 and with Fernandes' 115.54, printed 0.1959."""
    hv_118, hv_115 = _hv(_fernandes("C40", d_a2=118.54)), _hv(_fernandes("C40"))
    for key, value in (("H_V_tip_118.54", hv_118), ("H_V_tip_115.54", hv_115), ("H_V_printed", _t2("C40"))):
        record_property(key, value)
    assert hv_118 == pytest.approx(0.198629, abs=5e-7)


ISO = "ISO/TR 14179-2 sec. 8 three-stage bevel/spur unit"


def _iso_stage(stage):
    """H_V of a stage of ISO/TR 14179-2 section 8 from the printed tip contact ratios of Table 10.

    Stage A is a bevel stage: Eq. (14) on its equivalent spur gear (z_v1, u_v, beta_vb of 8.3.1.2); stages B, C
    are cylindrical: beta_b from alpha_n and beta (ISO 21771 Eq. (5), through ``pair_geometry``: m_n, x and b
    do not enter beta_b, so 1 mm, 0, 1 mm stand in)."""
    e1, e2 = (float(v) for v in _printed(HV, f"{ISO} Table 10 stage {stage}",
                                          "eps pinion; gear (tip contact ratios eps_1, eps_2)"))
    if stage == "A":
        beta_vb, u_v, z_v1 = (float(v) for v in _printed(HV, f"{ISO} 8.3.1.2 stage A", "beta_vb; u_v; z_v1"))
        return gear_loss_factor(z1=z_v1, u=u_v, beta_b_rad=math.radians(beta_vb), eps_1=e1, eps_2=e2)
    z1, z2 = (int(v) for v in _printed(HV, f"{ISO} Table 10 stage {stage}", "z pinion; gear"))
    alpha_n, beta = (float(v) for v in _printed(HV, f"{ISO} Table 10 stage {stage}", "alpha_n; beta"))
    beta_b = pair_geometry(z1, z2, 1.0, alpha_n, beta, 0.0, 0.0, 1.0).beta_b_rad
    u = float(_printed(HV, f"{ISO} Table 10 stage {stage}", "u")[0])     # printed 4.05 = 81/20 exactly
    return gear_loss_factor(z1=z1, u=u, beta_b_rad=beta_b, eps_1=e1, eps_2=e2)


@pytest.mark.parametrize("stage,screen", [("A", 0.2158), ("B", 0.1231), ("C", 0.1355)])
def test_H4_record_iso14179_2_stages(stage, screen, record_property):
    """H4 RECORD (F-GR-02..05): stages A, B, C from the printed (rounded) eps of Table 10, printed 0.216 (0.215
    used in the P_VZP line, F-GR-05), 0.124, 0.136."""
    hv = _iso_stage(stage)
    printed = (_printed(HV, f"{ISO} 8.3.1.2 stage A", "H_V")[0] if stage == "A"
               else _printed(HV, f"{ISO} 8.3.1.2 stage {stage}", f"mu_mz; H_V; P_VZP,{ {'B': 2, 'C': 3}[stage]}")[1])
    record_property("H_V_computed", hv)
    record_property("H_V_printed", printed)
    assert hv == pytest.approx(screen, abs=5e-5)


@pytest.mark.xfail(strict=True, reason="F-GR-08: Fernandes 2015b Eq. (2) printed without u in the denominator; "
                                       "Table 2 follows the form with u (H501, H951)")
@pytest.mark.parametrize("gear", ["H501", "H951"])
def test_H5_fernandes_eq2_as_printed(gear):
    """H5: Eq. (2) as printed, pi (u + 1)/(z1 cos(beta_b)) (...), does not give Table 2 (0.246 / 0.111)."""
    g = _fernandes(gear)
    printed_form = _hv(g) * (g.z2 / g.z1)        # the printed Eq. (2) lacks the u of the denominator
    _judge(printed_form, _t2(gear))


def _sliding_integral_hv(g):
    """H_V as its definition: (1 / (p_bt cos(beta_b))) * integral over A..E of share(y) |v1 - v2| / (omega1 r_b1).

    Rolling speeds from the flank radii (rho1 = T1Y, rho2 = T1T2 - T1Y, signed; omega2 = omega1 z1/z2 as in
    ``path_point``), spur load share 1/2 on A..B and D..E, 1 on B..D. The integrand is linear between the
    breakpoints A, B, C, D, E, so the trapezoid rule on those pieces is exact."""
    r_b1 = g.d_b1 / 2.0
    integrand = lambda y, share: share * abs(y - (g.T1T2 - y) * g.z1 / g.z2) / r_b1      # noqa: E731
    total = 0.0
    for lo, hi, share in ((g.T1A, g.T1B, 0.5), (g.T1B, g.T1D, 1.0), (g.T1D, g.T1E, 0.5)):
        cuts = [lo] + ([g.T1C] if lo < g.T1C < hi else []) + [hi]
        total += sum((b - a) * (integrand(a, share) + integrand(b, share)) / 2.0 for a, b in zip(cuts, cuts[1:]))
    return total / (g.p_bt * math.cos(g.beta_b_rad))


def _table_5_1():
    """SDP-SI Table 5-1 internal pair in ISO signs (z2 = -24, x2 = -0.5), b = 10 mm (b does not enter)."""
    m, alpha, z1, z2, x1, x2 = (float(v) for v in _printed(PAIRS, "SDPSI2026a Table 5-1", "m; alpha; z1; z2; x1; x2"))
    return pair_geometry(int(z1), -int(z2), m, alpha, 0.0, x1, -x2, 10.0)


@pytest.mark.parametrize("which", ["H501", pytest.param("Table 5-1 internal", marks=pytest.mark.xfail(strict=True, reason=(
    "MISS of H6 (rel 1e-12, plan refs_p1 items 3/4): closed form 0.111844, sliding integral 0.092828 (rel 0.20); "
    "the pair is outside the domain of Michaelis Eq. (5) (pitch point outside B..D: eps_1 0.140, eps_2 1.539 > 1); "
    "not a defect of r003")))])
def test_H6_identities(which):
    """H6: eps_1 + eps_2 = eps_alpha; the closed form equals the sliding integral (1 <= eps_alpha <= 2)."""
    g = _fernandes("H501") if which == "H501" else _table_5_1()
    assert 1.0 <= g.eps_alpha <= 2.0
    e1, e2 = _eps12(g)
    assert math.isclose(e1 + e2, g.eps_alpha, rel_tol=1e-12)
    assert math.isclose(_hv(g), _sliding_integral_hv(g), rel_tol=1e-12)


def test_H_bad_input():
    with pytest.raises(ValueError):
        gear_loss_factor(z1=0, u=2.0, beta_b_rad=0.0, eps_1=0.5, eps_2=0.5)
    with pytest.raises(ValueError):
        gear_loss_factor(z1=20, u=0.0, beta_b_rad=0.0, eps_1=0.5, eps_2=0.5)


# ---- G: SDP-SI / KHK pairs ------------------------------------------------------------------------------------------

def _k(g):
    """Tip alteration k [-] that keeps the standard clearance at a_w: SDP-SI h_a1 = (1 + y - x2) m with
    y = (a_w - a)/m_n, i.e. k = y - (x1 + x2) in ISO 21771 Eq. (33)."""
    return (g.a_w - g.a) / g.m_n - (g.x1 + g.x2)


def _tips_roots(g, beta_deg, *, k=0.0, h_a=1.0, h_f=1.25):
    """Tips (Eq. (33) with x + k) and roots (Eq. (34): h_a_star = -h_f) of both members [mm]."""
    z = (g.z1, g.z2)
    x = (g.x1, g.x2)
    d_a = [tip_diameter(z[i], g.m_n, beta_deg, x[i] + k, h_a) for i in (0, 1)]
    d_f = [tip_diameter(z[i], g.m_n, beta_deg, x[i], -h_f) for i in (0, 1)]
    return d_a, d_f


def _check(case, computed: dict, member=None):
    """Judge every printed quantity of ``case`` present in ``computed`` (lists for pinion; wheel); ``member``
    0 / 1 judges only the pinion / wheel value."""
    for quantity, value in computed.items():
        printed = _printed(PAIRS, case, quantity)
        values = value if isinstance(value, (list, tuple)) else [value]
        assert len(values) == len(printed), quantity
        pairs = list(zip(values, printed))
        for c, p in (pairs if member is None else [pairs[member]]):
            assert abs(c - float(p)) <= _half_unit(p), (case, quantity, c, p)


@pytest.mark.parametrize("quantity", ["alpha_w", "a_w", "d_a", "d_f"])
def test_G1_sdp_table_4_4_external(quantity):
    """G1: external spur pair, m 3, z 12/24, x 0.6/0.36; tips with the tip alteration k."""
    m, alpha, z1, z2, x1, x2 = (float(v) for v in _printed(PAIRS, "SDPSI2026a Table 4-4", "m; alpha; z1; z2; x1; x2"))
    g = pair_geometry(int(z1), int(z2), m, alpha, 0.0, x1, x2, 10.0)
    d_a, d_f = _tips_roots(g, 0.0, k=_k(g))
    values = {"alpha_w": math.degrees(g.alpha_wt_rad), "a_w": g.a_w, "d_a": d_a, "d_f": d_f}
    _check("SDPSI2026a Table 4-4", {quantity: values[quantity]})


@pytest.mark.parametrize("quantity", ["inv alpha_w", pytest.param("alpha_w", marks=pytest.mark.xfail(strict=True, reason=(
    "MISS of G2 (half a unit, plan refs_p1 items 3/4): printed 31.0937 deg, computed 31.093621 (1.59 half units); "
    "hypothesis, not a finding: the print reads alpha_w from the rounded inv alpha_w 0.060401, which passes"))),
    "a_w", "d_b", "d_w", "d_a", "d_f"])
def test_G2_sdp_table_5_1_internal(quantity):
    """G2: internal pair m 3, z 16/-24, x 0/-0.5 (ISO); no tip alteration (SDP-SI Table 5-1)."""
    g = _table_5_1()
    d_a, d_f = _tips_roots(g, 0.0)
    values = {"inv alpha_w": inv(g.alpha_wt_rad), "alpha_w": math.degrees(g.alpha_wt_rad), "a_w": g.a_w,
              "d_b": [g.d_b1, g.d_b2], "d_w": [g.d_w1, g.d_w2], "d_a": d_a, "d_f": d_f}
    assert d_a == [g.d_a1, g.d_a2]                   # pair_geometry builds the same tips from x
    _check("SDPSI2026a Table 5-1", {quantity: values[quantity]})


@pytest.mark.parametrize("z1", [49, 48, 47, 46, 45, 44, 43, 42])
def test_G3_sdp_table_5_4_small_tooth_difference(z1):
    """G3: internal, m 1, 20 deg, x1 0, z2 50 (ISO -50, x2 = -x2_KHK); alpha_w up to 61.06 deg (inv_inverse)."""
    case = f"SDPSI2026a Table 5-4 z1={z1}"
    x2_khk, aw, a_w, eps = _printed(PAIRS, case, "x2 (KHK sign); alpha_w; a_w; eps_alpha")
    g = pair_geometry(z1, -50, 1.0, 20.0, 0.0, 0.0, -float(x2_khk), 10.0)
    for c, p in ((math.degrees(g.alpha_wt_rad), aw), (g.a_w, a_w), (g.eps_alpha, eps)):
        assert abs(c - float(p)) <= _half_unit(p), (z1, c, p)


_G4_CAUSE = "hypothesis, not a finding: the table adds the rounded h_a 3.292 and h 6.748, or truncates"


@pytest.mark.parametrize("quantity,member", [
    ("alpha_t", None), ("alpha_wt", None), ("a_w", None), ("d_b", None), ("d_w", None),
    pytest.param("d_a", 0, marks=pytest.mark.xfail(strict=True, reason=(
        "MISS of G4 (half a unit, plan refs_p1 items 3/4): d_a1 printed 48.153, computed 48.153905 (1.81 half units); "
        + _G4_CAUSE))),
    ("d_a", 1),
    pytest.param("d_f", 0, marks=pytest.mark.xfail(strict=True, reason=(
        "MISS of G4 (half a unit, plan refs_p1 items 3/4): d_f1 printed 34.657, computed 34.657759 (1.52 half units); "
        + _G4_CAUSE))),
    ("d_f", 1)])
def test_G4_sdp_table_6_1_helical_normal(quantity, member):
    """G4: helical pair, normal system, m_n 3, 20 deg, beta 30 deg, z 12/60, x_n 0.09809/0; tips with k."""
    m_n, alpha_n, beta, z1, z2, x1, x2 = (float(v) for v in _printed(
        PAIRS, "SDPSI2026b Table 6-1", "m_n; alpha_n; beta; z1; z2; x_n1; x_n2"))
    g = pair_geometry(int(z1), int(z2), m_n, alpha_n, beta, x1, x2, 50.0)
    d_a, d_f = _tips_roots(g, beta, k=_k(g))
    values = {"alpha_t": math.degrees(g.alpha_t_rad), "alpha_wt": math.degrees(g.alpha_wt_rad), "a_w": g.a_w,
              "d_b": [g.d_b1, g.d_b2], "d_w": [g.d_w1, g.d_w2], "d_a": d_a, "d_f": d_f}
    _check("SDPSI2026b Table 6-1", {quantity: values[quantity]}, member=member)


@pytest.mark.parametrize("quantity", ["alpha_wt", "a_w", "d_w", "d_a", "d_f"])
def test_G5_sdp_table_6_3_helical_radial(quantity):
    """G5: helical pair, radial system (m_t 3, alpha_t 20 deg, x_t 0.34462/0), converted by SDP-SI Eq. (6-12) to
    the normal system r003 takes; the radial-system rack has h_a = m_t, h_f = 1.25 m_t, i.e. h_a* = 1/cos(beta),
    h_f* = 1.25/cos(beta) per m_n (the ISO 53 rack is in the normal plane)."""
    m_t, alpha_t, beta, z1, z2, x1_t, x2_t = (float(v) for v in _printed(
        PAIRS, "SDPSI2026b Table 6-3", "m_t; alpha_t; beta; z1; z2; x_t1; x_t2"))
    cb = math.cos(math.radians(beta))
    alpha_n = math.degrees(math.atan(math.tan(math.radians(alpha_t)) * cb))
    g = pair_geometry(int(z1), int(z2), m_t * cb, alpha_n, beta, x1_t / cb, x2_t / cb, 50.0)
    d_a, d_f = _tips_roots(g, beta, k=_k(g), h_a=1.0 / cb, h_f=1.25 / cb)
    values = {"alpha_wt": math.degrees(g.alpha_wt_rad), "a_w": g.a_w, "d_w": [g.d_w1, g.d_w2], "d_a": d_a,
              "d_f": d_f}
    _check("SDPSI2026b Table 6-3", {quantity: values[quantity]})


@pytest.mark.parametrize("quantity", ["eps_alpha", pytest.param("eps_beta", marks=pytest.mark.xfail(strict=True, reason=(
    "MISS of G6 (half a unit, plan refs_p1 items 3/4): printed 2.6525, computed 2.652582 (1.65 half units); "
    "hypothesis, not a finding: the print truncates 50 sin(30 deg) / (3 pi) = 2.65258")))])
def test_G6_sdp_contact_ratios_of_table_6_1_pair(quantity):
    """G6: eps_alpha 1.2939 (Table 11-1, with the tips of Table 6-1 incl. k) and eps_beta 2.6525 (b = 50)."""
    m_n, alpha_n, beta, z1, z2, x1, x2 = (float(v) for v in _printed(
        PAIRS, "SDPSI2026b Table 6-1", "m_n; alpha_n; beta; z1; z2; x_n1; x_n2"))
    case = "SDPSI2026c 11.1 example (Table 6-1 pair)"
    b = float(_printed(PAIRS, case, "b")[0])
    g0 = pair_geometry(int(z1), int(z2), m_n, alpha_n, beta, x1, x2, b)
    d_a, _ = _tips_roots(g0, beta, k=_k(g0))
    g = pair_geometry(int(z1), int(z2), m_n, alpha_n, beta, x1, x2, b, d_a1=d_a[0], d_a2=d_a[1])
    _check(case, {quantity: {"eps_alpha": g.eps_alpha, "eps_beta": g.eps_beta}[quantity]})


KHK = [r["case"].split("z2=")[1] for r in PAIRS if r["case"].startswith("KHK2025")]


@pytest.mark.parametrize("z2", KHK)
def test_G7_record_khk_interference_limits(z2, record_property):
    """G7 RECORD (D12): KHK p. 208 limits, x = 0 and 20 deg ASSUMED (not printed): SDP-SI Eqs (5-2)-(5-10)."""
    lim = internal_interference_limits(-int(z2))
    computed = (lim["z1_min_involute"], lim["z1_max_trochoid"], lim["z1_max_trimming"])
    printed = tuple(int(v) for v in _printed(PAIRS, f"KHK2025 p. 208 z2={z2}",
                                             "z1 lower (involute); z1 upper (trochoid); z1 upper (trimming)"))
    record_property("limits_computed", computed)
    record_property("limits_printed", printed)
    record_property("agree", computed == printed)
    # certain: every limit exists and is a pinion smaller than the ring
    assert all(c is not None and 0 < c < int(z2) for c in computed)


def test_G7_record_sdp_table_5_4_statement(record_property):
    """G7 RECORD: SDP-SI 5.3 says the Table 5-4 pairs have no involute or trochoid interference but trimming
    interference; the conditions with the shifts of Table 5-4 (x2 ISO = -x2_KHK)."""
    flags = {}
    for z1 in (49, 48, 47, 46, 45, 44, 43, 42):
        x2_khk = float(_printed(PAIRS, f"SDPSI2026a Table 5-4 z1={z1}", "x2 (KHK sign); alpha_w; a_w; eps_alpha")[0])
        lim = internal_interference_limits(-50, x2=-x2_khk)
        i = lim["z1"].index(z1)
        flags[z1] = (lim["involute_ok"][i], lim["trochoid_ok"][i], lim["trimming_ok"][i])
    record_property("involute_trochoid_trimming_ok", flags)
    record_property("statement_holds", all(f == (True, True, False) for f in flags.values()))
    assert len(flags) == 8


def test_G8_internal_identities():
    """G8: internal-pair identities of ISO 21771 with D-0010 signs, rel 1e-12."""
    g = _table_5_1()
    # Eq. (58) with positive diameters: a_w cos(alpha_wt) = (d_b2 - d_b1)/2; T1T2 signed (Eq. (87))
    assert math.isclose(g.a_w * math.cos(g.alpha_wt_rad), (g.d_b2 - g.d_b1) / 2.0, rel_tol=1e-12)
    assert g.T1T2 < 0 and math.isclose(g.T1T2, -g.a_w * math.sin(g.alpha_wt_rad), rel_tol=1e-12)
    # Eq. (77) with the sign factor on the bracket (vault note 2026-10-15): g_alpha from the tips
    r = lambda d: d / 2.0                                                                       # noqa: E731
    g_alpha = (math.sqrt(r(g.d_a1) ** 2 - r(g.d_b1) ** 2)
               - (math.sqrt(r(g.d_a2) ** 2 - r(g.d_b2) ** 2) - g.a_w * math.sin(g.alpha_wt_rad)))
    assert math.isclose(g.g_alpha, g_alpha, rel_tol=1e-12) and g.g_alpha > 0
    # the pitch point is on the line of action between T1 and C of the ring: rho_C2 = T1T2 - T1C = -r_b2 tan(alpha_wt)
    assert math.isclose(g.T1T2 - g.T1C, -r(g.d_b2) * math.tan(g.alpha_wt_rad), rel_tol=1e-12)
    # x = 0: no change of the working angle or the centre distance (|z2| = 60: a ring of 24 teeth with x = 0 has
    # its tip inside the base circle, SDP-SI Eq. (5-5) needs |z2| > 34 at 20 deg)
    g0 = pair_geometry(16, -60, 3.0, 20.0, 10.0, 0.0, 0.0, 10.0)
    assert math.isclose(g0.alpha_wt_rad, g0.alpha_t_rad, rel_tol=1e-12)
    assert math.isclose(g0.a_w, g0.a, rel_tol=1e-12) and math.isclose(g0.a, (g0.d2 - g0.d1) / 2.0, rel_tol=1e-12)
    # signed tip: the ring's addendum points inward, d - 2 m_n (h_a* + x)
    assert math.isclose(tip_diameter(-24, 3.0, 0.0, -0.5), 72.0 - 2.0 * 3.0 * (1.0 - 0.5), rel_tol=1e-12)
    assert tip_diameter(24, 3.0, 0.0, 0.5) == 24 * 3.0 + 2.0 * 3.0 * 1.5


def test_G_bad_input():
    with pytest.raises(ValueError):
        pair_geometry(24, -16, 3.0, 20.0, 0.0, 0.0, 0.0, 10.0)        # ring smaller than the pinion
    with pytest.raises(ValueError):
        pair_geometry(16, 0, 3.0, 20.0, 0.0, 0.0, 0.0, 10.0)
    with pytest.raises(ValueError):
        internal_interference_limits(60)                               # ring must be signed negative
    with pytest.raises(ValueError):
        internal_interference_limits(-30)                              # tip inside base circle (Eq. (5-5))
