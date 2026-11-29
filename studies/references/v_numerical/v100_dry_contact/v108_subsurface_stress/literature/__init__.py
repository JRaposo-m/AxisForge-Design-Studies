"""The published values v108 knows: Love 1929 (uniform pressure on a strip and on a circle, sigma = 1/4).

``published/love1929_test_data.csv`` is copied unchanged from the vault L5a verification of Love 1929
(`06_Library/lubrication/ehl/_evidence/slippy_sources_l5a/Love1929_test_data.csv`, every row checked on the page
images; the printed 0.0109 p of p. 415 is flagged there: the printed formula gives 0.01073). The Hertz
references (Johnson 1985) are r101's, through its own `published/`.
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import read_records_csv

from studies.references.v_numerical.v100_dry_contact.v101_hertz_point.literature import LiteratureCase

from ..construction import uniform_circle

__all__ = ["cases", "love_circle_axis", "PUBLISHED"]

PUBLISHED = Path(__file__).with_name("published")


def _rows() -> list[dict]:
    return read_records_csv(PUBLISHED / "love1929_test_data.csv")


def love_circle_axis() -> list[dict]:
    """Love's printed values on the axis of a uniform circle of pressure, sigma = 1/4 (case RC-Love1929-02)."""
    return [r for r in _rows() if r["case"].startswith("RC-Love1929-02")]


def cases() -> list[LiteratureCase]:
    """One published system: Love's uniform circle of pressure (sigma = 1/4), U1."""
    return [LiteratureCase("love1929_uniform_circle", uniform_circle, _rows(),
                           "Love1929 sec. 6, p. 415 (2) and Table VI p. 418, sigma = 1/4")]
