"""The published rows v306 knows.

``published/Houpert1985_test_data.csv``, ``SeabraCamposSottomayor2002_test_data.csv`` and
``ISO_TR_14179-2_2001_test_data.csv`` are copied unchanged from the vault harvest
(`06_Library/_evidence/reference_harvest/test_data/`, the same files as r302's). ``axisforge_inherited_tables.csv``
re-hosts, as data, the printed tables the AxisForge unit tests use (Larsson-Andersson 2000 Tables 2-3, Seeton 2006
Tables 2 and 4; catalogue LU-054, LU-055): READY-INHERITED, transcribed once in AxisForge and not re-checked here.
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import read_records_csv

__all__ = ["PUBLISHED", "rows", "value", "inherited"]

PUBLISHED = Path(__file__).with_name("published")
_TEXT = ("case", "quantity", "unit", "value", "printed_page", "kind", "resolution", "note")   # kept as printed


def rows(key: str) -> list[dict]:
    """The rows of ``published/<key>_test_data.csv`` (or ``<key>.csv``) as dicts of text."""
    path = PUBLISHED / f"{key}_test_data.csv"
    return read_records_csv(path if path.exists() else PUBLISHED / f"{key}.csv", text_fields=_TEXT)


def value(key: str, case_start: str, quantity: str) -> str:
    """The one printed value (text) of a row whose case starts with ``case_start`` and whose quantity is given."""
    got = [r["value"] for r in rows(key) if r["case"].startswith(case_start) and r["quantity"] == quantity]
    if len(got) != 1:
        raise KeyError(f"{key}: {case_start!r} / {quantity!r} matched {len(got)} rows")
    return got[0]


def inherited(case_start: str) -> list[float]:
    """The numbers of one re-hosted AxisForge table row (``value`` split on ';' and blanks)."""
    text = value("axisforge_inherited_tables", case_start, next(
        r["quantity"] for r in rows("axisforge_inherited_tables") if r["case"].startswith(case_start)))
    return [float(x) for x in text.replace(";", " ").split()]
