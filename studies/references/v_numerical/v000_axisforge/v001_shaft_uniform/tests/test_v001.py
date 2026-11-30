"""Fast tests of v001: the system, the comparator on a coarse mesh, the reduced-integration identity, the literature."""
import math

import numpy as np
import pytest
from axisforge.core.loads import DistributedRadialLoad, LoadPlane, RadialLoad
from axisforge.outputs._format import read_records_csv

from studies.references.r_analytical.r000_axisforge.r001_beams import DistributedLoad, Segment, solve_stepped
from studies.references.v_numerical.v000_axisforge.v001_shaft_uniform import (THEORIES, check, kga_reduced_integration, literature, section,
                                                       uniform_shaft)
from studies.references.v_numerical.v000_axisforge.v001_shaft_uniform.check import TOL_NODAL, end_couples, node_value, reference
from studies.references.v_numerical.v000_axisforge.v001_shaft_uniform.study import solve


@pytest.fixture(scope="module")
def system():
    return uniform_shaft()


def test_the_system_is_returned_unsolved_with_one_force_per_plane(system):
    assert [b.position for b in system.bearings] == [25.0, 175.0]
    assert [b.arrangement for b in system.bearings] == ["locating", "non-locating"]
    (F1, F2) = system.radial_loads
    assert F1.component(LoadPlane.XZ) == pytest.approx(-500.0) and F2.component(LoadPlane.XY) == pytest.approx(200.0)


@pytest.mark.parametrize("theory", ["euler_bernoulli", "timoshenko/cowper/single_point"])
def test_check_passes_on_the_coarsest_mesh(system, theory):
    settings = THEORIES[theory]
    rows = check(system, solve(system, settings, 8), settings)
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    expected = {"C1", "C2", "C3"} if theory == "euler_bernoulli" else {"C3", "C4"}
    assert {r["id"] for r in judged} == expected and {r["plane"] for r in judged} == {"XZ", "XY"}
    assert all(r["verdict"] == "PASS" for r in judged), judged


def test_one_point_timoshenko_error_is_second_order(system):
    """T1 (RECORD) halves the element and divides the nodal error by 4 (kga_reduced_integration)."""
    settings = THEORIES["timoshenko/cowper/single_point"]
    err = [max(r["rel_err"] for r in check(system, solve(system, settings, n), settings)
               if r["id"] == "T1" and r["quantity"] == "v") for n in (8, 16)]
    assert err[0] / err[1] == pytest.approx(4.0, rel=0.02)


def test_kga_reduced_integration_gives_onate_eq_2_41():
    """One element, cantilever: h/kGA_eff + h^3/(3 EI) = h/kGA + h^3/(4 EI) (Onate Eq. (2.41), PDF p. 84)."""
    EI, kGA, h = 1.6e9, 2.2e7, 50.0
    k = kga_reduced_integration(kGA, EI, h)
    assert h / k + h**3 / (3 * EI) == pytest.approx(h / kGA + h**3 / (4 * EI), rel=1e-14)


def test_section_uses_the_override_for_timoshenko_only(system):
    EI, kGA = section(system, THEORIES["timoshenko/cowper/single_point"], kGA_override=1.0)
    assert EI == pytest.approx(210000.0 * math.pi * 20.0**4 / 64.0) and kGA == 1.0
    assert section(system, THEORIES["euler_bernoulli"], kGA_override=1.0)[1] is None


def test_onate_table_2_1_two_elements():
    """r_w = 0.9375 for 2 elements (printed 0.938, PDF p. 84), lambda -> inf."""
    case = literature.cases()[0]
    s = case.build()
    EI, _ = section(s, THEORIES["euler_bernoulli"])
    L, P = literature.HALF_LENGTH_MM, literature.TIP_FORCE_N
    r = solve(s, THEORIES["timoshenko/cowper/single_point"], 4, kGA_override=literature.SLENDER_KGA_FACTOR * EI / L**2)
    assert node_value(r, L, "v_xz") / (-P * L**3 / (3 * EI)) == pytest.approx(0.9375, abs=1e-5)


def test_onate_fig_1_17_central_deflection_in_mm():
    """|P| L^3 / (48 EI) = 131.25 m with Onate's printed I (Fig. 1.17, PDF p. 65), on 2 elements."""
    s = literature.cases()[1].build("point")
    r = solve(s, THEORIES["euler_bernoulli"], 2)
    assert node_value(r, 2000.0, "v_xz") / literature.M_TO_MM == pytest.approx(-4.0**3 / (48 * 47619.05 * 2.133e-7), rel=1e-9)


def test_literature_rows_carry_their_pages():
    cases = literature.cases()
    assert [c.name for c in cases] == ["onate2013_table_2_1", "onate2013_table_1_1", "onate2013_table_2_3"]
    assert [r["value"] for r in cases[0].published] == [0.75, 0.938, 0.984, 0.996, 0.999]
    assert all(r["pdf_page"] and r["source_key"] == "Onate2013_vol2" for c in cases for r in c.published)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        literature.onate_fig_1_17("couple")
    with pytest.raises(ValueError):
        uniform_shaft(supports_mm=(25.0, 250.0))
    assert np.isfinite(kga_reduced_integration(1e7, 1e9, 1.0))


def test_c4_is_record_with_a_distributed_load():
    """kGA_eff holds for point loads only (R5-25): with a uniform load C4 is RECORD, not a false MISS."""
    s = literature.onate_table_2_3(0.1)
    settings = THEORIES["timoshenko/cowper/single_point"]
    rows = check(s, solve(s, settings, 8, kGA_override=literature.kga_square(0.1)), settings,
                 kGA_override=literature.kga_square(0.1))
    assert {r["verdict"] for r in rows if r["id"] == "C4"} == {"RECORD"}


# --- C4b, L5, L6 (README section 6; plan refs_p1 item 2, closes R5-25) ------------------------------------------
ONE_POINT = THEORIES["timoshenko/cowper/single_point"]

# Symbolic one-element cases (SY-001, SY-003 print formulas, "any values"): mm, N, N/mm. L != 1 on purpose: the
# misprint RH-SY-F1 is a missing factor L, invisible at L = 1.
L_MM, EI_NMM2, KGA_N, Q_N_PER_MM = 50.0, 1.6e9, 2.2e7, 3.0

# The formulas of literature/published/onate2013_vol2.csv (copied from the harvest), keyed by their printed text;
# a test fails if the CSV text and the code below drift apart. GA* is Onate's corrected shear stiffness k G A.
_FORMULAS = {
    "q (L/GA* + L^3/(8EI))": lambda q, L, EI, GA: q * (L / GA + L**3 / (8 * EI)),
    "q L^2/(4EI)": lambda q, L, EI, GA: q * L**2 / (4 * EI),
    "q L^2/(2 GA*) + q L^4/(8 EI)": lambda q, L, EI, GA: q * L**2 / (2 * GA) + q * L**4 / (8 * EI),
    "q L^3/(4 EI)": lambda q, L, EI, GA: q * L**3 / (4 * EI),
    "q L^4/(8 EI_y)": lambda q, L, EI, GA: q * L**4 / (8 * EI),
    "q L^3/(6 EI_y)": lambda q, L, EI, GA: q * L**3 / (6 * EI),
    "-qL": lambda q, L, EI, GA: -q * L,
    "-qL^2/2": lambda q, L, EI, GA: -q * L**2 / 2,
}


def _onate_rows(table: str, kind: str) -> dict:
    """``{symbol: value}`` of the rows of one Onate table and kind (printed or corrected formula text)."""
    return {r["symbol"]: r["value"] for r in read_records_csv(literature.PUBLISHED)
            if r["table"] == table and r["kind"] == kind}


def _printed(table: str, kind: str, symbol: str) -> float:
    """Value of the CSV formula ``symbol`` of ``table`` / ``kind`` at the one-element inputs above."""
    return _FORMULAS[_onate_rows(table, kind)[symbol]](Q_N_PER_MM, L_MM, EI_NMM2, KGA_N)


def _one_element_cantilever(kGA, couples=()):
    """r001: cantilever clamped at x = 0 (v = theta = 0), length L, uniform q along +v over [0, L]."""
    return solve_stepped([], [DistributedLoad(0.0, L_MM, lambda x: Q_N_PER_MM)], 0.0, None,
                         [Segment(0.0, L_MM, EI_NMM2, kGA)], L_MM, couples=list(couples))


def _shaft_with_partial_load(sign: float):
    """v001 shaft, F1 and a uniform load over [50, 150] mm (nodes of n = 8), at 30 deg: both planes loaded."""
    return uniform_shaft(loads=[RadialLoad(75.0, 500.0, theta_deg=270.0, label="F1"),
                                DistributedRadialLoad(50.0, 150.0, sign * 800.0, theta_deg=30.0, label="q")])


@pytest.mark.parametrize("sign", [+1.0, -1.0])
def test_C4b_one_point_timoshenko_with_a_partial_uniform_load(sign):
    """C4b: FEM = r01 at kGA_eff + couples -q h^2/12 at x_lo, +q h^2/12 at x_hi (rel 1e-9); C4 stays RECORD."""
    s = _shaft_with_partial_load(sign)
    rows = check(s, solve(s, ONE_POINT, 8), ONE_POINT)
    c4b = [r for r in rows if r["id"] == "C4b"]
    assert {(r["plane"], r["quantity"]) for r in c4b} == {(p, q) for p in ("XZ", "XY") for q in ("v", "theta")}
    assert all(r["verdict"] == "PASS" and r["tol"] == TOL_NODAL for r in c4b), c4b
    assert {r["verdict"] for r in rows if r["id"] == "C4"} == {"RECORD"}


def test_C4b_couple_sign_is_load_bearing():
    """The opposite couples (+q h^2/12 at x_lo) miss by far more than TOL_NODAL: the sign is checked, not assumed."""
    s = _shaft_with_partial_load(1.0)
    r = solve(s, ONE_POINT, 8)
    x = np.asarray(r.x_nodes)
    h = float(x[1] - x[0])
    cpl = end_couples(s, x)
    flipped = {p: [(xc, -c) for xc, c in v] for p, v in cpl.items()}
    ref = reference(s, ONE_POINT, h_mm=h, extra_couples=flipped)["XZ"]
    assert np.max(np.abs(r.v_xz - ref.v(x))) / np.max(np.abs(ref.v(x))) > 1e-3


def test_C4b_end_couples_values():
    """Two couples per load and plane, -q h^2/12 at x_lo and +q h^2/12 at x_hi, q the plane intensity [N/mm]."""
    s = _shaft_with_partial_load(1.0)
    x = np.linspace(0.0, 200.0, 9)                                     # h = 25 mm
    q_xy = 800.0 / 100.0 * math.cos(math.radians(30.0))                # [N/mm] along +Y
    (lo, c_lo), (hi, c_hi) = end_couples(s, x)["XY"]
    assert (lo, hi) == (50.0, 150.0)
    assert c_lo == pytest.approx(-q_xy * 25.0**2 / 12.0, rel=1e-14) and c_hi == pytest.approx(-c_lo, rel=1e-14)


def test_C4b_refused_with_its_reason():
    """Preconditions: uniform mesh, ends on nodes, constant intensity; otherwise end_couples raises, check has no C4b."""
    s = _shaft_with_partial_load(1.0)
    with pytest.raises(ValueError, match="not uniform"):
        end_couples(s, [0.0, 25.0, 50.0, 100.0, 150.0, 200.0])
    with pytest.raises(ValueError, match="not a node"):
        end_couples(s, np.linspace(0.0, 200.0, 3))                     # h = 100 mm: x_lo = 50 is not a node
    variable = uniform_shaft(loads=[DistributedRadialLoad(50.0, 150.0, lambda x: 1.0 + 0.01 * x, theta_deg=270.0)])
    with pytest.raises(ValueError, match="variable intensity"):
        end_couples(variable, np.linspace(0.0, 200.0, 9))
    rows = check(variable, solve(variable, ONE_POINT, 8), ONE_POINT)
    assert "C4b" not in {r["id"] for r in rows}


def test_L5_one_element_cantilever_matches_onate_2_43_corrected():
    """L5: r01 at kGA_eff (h = L) + the C4b couples = Onate (2.43) corrected (RH-SY-F1), rel 1e-12."""
    k_eff = kga_reduced_integration(KGA_N, EI_NMM2, L_MM)
    c = Q_N_PER_MM * L_MM**2 / 12.0
    sol = _one_element_cantilever(k_eff, [(0.0, -c), (L_MM, c)])
    assert float(sol.v(L_MM)) == pytest.approx(_printed("Eq. (2.43)", "corrected", "w2"), rel=1e-12)
    assert float(sol.theta(L_MM)) == pytest.approx(_printed("Eq. (2.43)", "corrected", "theta2"), rel=1e-12)


@pytest.mark.xfail(strict=True, reason="RH-SY-F1: Onate (2.43) as printed misses a factor L in every term")
def test_L5_onate_2_43_as_printed_is_refused():
    """The printed (2.43) is dimensionally wrong (q L/GA* is not a length); it must not match r01 + couples."""
    k_eff = kga_reduced_integration(KGA_N, EI_NMM2, L_MM)
    c = Q_N_PER_MM * L_MM**2 / 12.0
    sol = _one_element_cantilever(k_eff, [(0.0, -c), (L_MM, c)])
    assert float(sol.v(L_MM)) == pytest.approx(_printed("Eq. (2.43)", "published", "w2"), rel=1e-12)
    assert float(sol.theta(L_MM)) == pytest.approx(_printed("Eq. (2.43)", "published", "theta2"), rel=1e-12)


def test_L6_onate_example_1_4a_euler_bernoulli_cantilever():
    """L6: Example 1.4a (one Euler-Bernoulli element, nodally exact) vs r01: w2, (dw/dx)2, R1, M1, rel 1e-12.

    Onate's q, w, R and M share r01's signs: q along +v, reactions of the clamp on the beam along +v, the
    clamp couple from +x toward +v (moment equilibrium about the clamp: M1 + q L^2/2 = 0).
    """
    sol = _one_element_cantilever(None)
    got = {"w2": float(sol.v(L_MM)), "(dw/dx)2": float(sol.theta(L_MM)), "R1": sol.R_A, "M1": sol.C_A}
    assert set(_onate_rows("Example 1.4a", "published")) == set(got)
    for sym, value in got.items():
        assert value == pytest.approx(_printed("Example 1.4a", "published", sym), rel=1e-12), sym


def test_onate_formula_rows_are_the_coded_ones():
    """Every SY-001 / SY-003 row of the CSV is a formula the tests evaluate, with its PDF page (85, 49)."""
    rows = [r for r in read_records_csv(literature.PUBLISHED) if r["table"] in ("Eq. (2.43)", "Example 1.4a")]
    assert len(rows) == 8 and all(r["value"] in _FORMULAS for r in rows)
    assert {r["pdf_page"] for r in rows} == {85.0, 49.0}
