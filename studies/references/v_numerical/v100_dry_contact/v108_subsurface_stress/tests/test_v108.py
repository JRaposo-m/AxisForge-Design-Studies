"""Fast tests of v108 (small grids; the judged resolutions are the study's): systems, every check, the run glue."""
import math

import pytest

from studies.references.v_numerical.v100_dry_contact.v108_subsurface_stress import (check, hertz_circle, hertz_line,
                                                                                    literature, one_cell,
                                                                                    uniform_circle)


def test_systems_are_unevaluated_pressures():
    c = hertz_circle(8.0)
    assert c.p.shape[0] % 2 == 1 and c.p[c.c0, c.c1] == pytest.approx(c.p0) and c.hertz.shape == "sphere"
    g = hertz_circle(8.0, d0_over_d1=2.0)
    assert g.d0 == pytest.approx(2 * g.d1) and g.a / g.d0 == pytest.approx(8.0)
    s = hertz_line(8.0)
    assert s.d1 * s.p.shape[1] == pytest.approx(400 * s.a) and (s.p[:, 0] == s.p[:, -1]).all()
    u = uniform_circle(8.0)
    assert u.nu == 0.25 and u.p.max() == 1.0


@pytest.mark.parametrize("d0, d1", [(1e-6, 1e-6), (2e-6, 1e-6), (0.5e-6, 1e-6)])
def test_K1_K2_kernels_against_r102(d0, d1):
    rows = check(one_cell(d0, d1, n=3))
    assert len(rows) == 6 and all(r["verdict"] == "PASS" for r in rows)


def test_H1_S1_circle_coarse_is_recorded_and_symmetric():
    rows = check(hertz_circle(8.0))
    h1 = [r for r in rows if r["id"] == "H1"]
    assert all(r["verdict"] == "RECORD" for r in h1)                       # a/d 8 < 32: not judged
    assert max(r["rel_err"] for r in h1 if r["quantity"].endswith("p0") and "max |error|" in r["quantity"]) < 0.01
    (s1,) = [r for r in rows if r["id"] == "S1"]
    assert s1["verdict"] == "PASS"


def test_H2_line_coarse_and_the_sign_of_the_rolling_shear():
    rows = check(hertz_line(8.0))
    sign = [r for r in rows if r["quantity"].startswith("sign of tau_xz")][0]
    assert sign["measured"] == 1.0 and all(r["verdict"] == "RECORD" for r in rows)


def test_U1_needs_love_poisson_ratio_and_reads_the_published_value():
    assert {r["quantity"] for r in literature.love_circle_axis()} >= {"max S/p", "z/a where sigma_rr changes sign"}
    rows = check(uniform_circle(8.0))
    assert rows[0]["reference"] == pytest.approx(0.689) and math.isfinite(rows[0]["measured"])
    with pytest.raises(ValueError):
        check(uniform_circle(8.0, nu=0.3))


def test_run_glue_on_tiny_sweeps(tmp_path, monkeypatch):
    from studies.references.v_numerical.v100_dry_contact.v108_subsurface_stress import study
    monkeypatch.setattr(study, "CELLS", ((1e-6, 1e-6),))
    monkeypatch.setattr(study, "A_OVER_D", (4.0, 8.0, 16.0))
    monkeypatch.setattr(study, "B_OVER_D", (4.0,))
    monkeypatch.setattr(study, "U_OVER_D", (4.0,))
    monkeypatch.setattr(study, "A_OVER_D_JUDGED", 4.0)
    out = study.run(tmp_path)
    assert (tmp_path / "v108_check.csv").is_file() and len(out["convergence"]) == 1
    assert all(p.is_file() for p in out["figures"]) and len(out["figures"]) == 3
