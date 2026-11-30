"""Tests of v307: every judged check passes at the README tolerance; the RECORD rows are the expected ones."""
import math

import pytest

from studies.references.v_numerical.v300_lubrication.v307_lubricant_laws import build, check, literature

ROWS = check(build())


def test_every_law_case_is_built_unevaluated():
    cases = build()
    assert {c.library for c in cases} == {"AxisForge", "SlipPY"}
    assert {c.law for c in cases} == {"barus", "roelands_houpert", "dowson_higginson", "reduced_pressure"}
    assert all(callable(c.evaluate) for c in cases)


@pytest.mark.parametrize("row", [r for r in ROWS if r["verdict"] != "RECORD"],
                         ids=lambda r: f"{r['id']}-{r['name']}-{r['quantity']}")
def test_judged_rows_pass(row):
    assert row["verdict"] == "PASS", row


def test_record_rows_are_the_announced_ones():
    rec = [r for r in ROWS if r["verdict"] == "RECORD"]
    assert {r["id"] for r in rec} == {"L1", "R3", "R5", "R7"}
    assert {r["name"] for r in rec if r["id"] == "L1"} == {
        "AxisForge Roelands (pressure, Bair constants)", "AxisForge DowsonHigginson (universal 1.67 GPa, 6.67)",
        "SlipPY roelands (p_0 = 1.96e8 Pa, the source value)"}


def test_other_constant_sets_differ_by_their_published_amount():
    """RECORD rows: the constant sets differ by the amounts their sources state (Bair vs Houpert Roelands: the pole
    constants differ by 0.008 % / 0.04 %, which the exponent grows to about 0.5 % at 2 GPa; DH classic vs 0.59/1.34:
    about 0.7 % at 1 GPa; Walther a 0.7: 103.39)."""
    by = {(r["id"], r["name"]): r for r in ROWS}
    assert by[("L1", "AxisForge DowsonHigginson (universal 1.67 GPa, 6.67)")]["err"] == pytest.approx(0.008, abs=0.003)
    assert by[("L1", "AxisForge Roelands (pressure, Bair constants)")]["err"] < 1e-2
    walther = [r for r in ROWS if r["id"] == "R5"]
    assert [round(r["measured"], 2) for r in walther] == [103.55, 103.39]


def test_turbo33_Z_is_the_finding():
    (r3,) = [r for r in ROWS if r["id"] == "R3"]
    assert r3["measured"] == pytest.approx(0.601, abs=5e-4) and r3["reference"] == 0.567


def test_literature_reads_printed_text():
    assert literature.value("Houpert1985", "App. 1 Mobil Jet II", "eta0 at 340.4 K") == "9.80e-3"
    assert literature.inherited("LarssonAndersson2000 Table 2 paraffinic") == [0.137, 1.72, 0.54]
    assert all(math.isfinite(r["measured"]) for r in ROWS)
