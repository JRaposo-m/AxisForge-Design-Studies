"""The published rows v302 knows (``published/Nijenbanning1994_kweh_cases.csv``, a slim copy of the vault harvest rows).

Nijenbanning, Venner and Moes (1994) Table 1 (inputs and derived groups of the two Kweh et al. cases A and B, printed p. 220) and Table 2
(``h_min`` and ``h_cen`` in micrometres on levels 5-8, ``n_x`` 33 to 257 nodes along X, and the values of Kweh et al.). The film is dimensional
(micrometres, for the printed ``R_x`` and ``F``); ``check`` makes it dimensionless with the Hertz scales of the printed contact.
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import read_records_csv

__all__ = ["PUBLISHED", "rows", "films", "level_of", "printed"]

PUBLISHED = Path(__file__).with_name("published")
_TEXT = ("source", "table", "case", "level", "unit", "quantity", "note")


def rows(key: str = "Nijenbanning1994_kweh_cases") -> list[dict]:
    """The rows of ``published/<key>.csv``."""
    return read_records_csv(PUBLISHED / f"{key}.csv", text_fields=_TEXT)


def films(case: str, level: str) -> dict[str, float]:
    """``{"h_cen": value, "h_min": value}`` [um] of Table 2, case ``"A"`` or ``"B"``, level ``"5"`` .. ``"8"`` or ``"Kweh"``."""
    return {r["quantity"]: r["value"] for r in rows() if r["table"] == "Table 2" and r["case"] == case and r["level"] == level}


def level_of(n_x: int) -> str | None:
    """The level of Table 2 with ``n_x`` nodes along X (``2^level + 1``), None when the table has none."""
    return next((r["level"] for r in rows() if r["table"] == "Table 2" and r["n_x"] == n_x), None)


def printed(case: str, quantity: str) -> float:
    """The one printed value of ``quantity`` (``M``, ``L``, ``alpha_bar``, ``eta0``, ...) of Table 1, case ``"A"`` or ``"B"``."""
    got = [r["value"] for r in rows() if r["table"] == "Table 1" and r["case"] == case and r["quantity"] == quantity]
    if len(got) != 1:
        raise KeyError(f"Table 1 {case!r} / {quantity!r} matched {len(got)} rows")
    return got[0]
