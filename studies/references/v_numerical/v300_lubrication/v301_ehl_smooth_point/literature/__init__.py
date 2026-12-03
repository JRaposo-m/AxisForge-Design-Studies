"""The published rows v301 knows (``published/*.csv``, slim copies of the vault harvest rows with their pages).

``VennerLubrecht2000_circular.csv``: Tables 6.9-6.10, 6.12-6.15 (film ``H_c``, ``H_m`` per grid) and the printed inputs
of Tables 6.2-6.3 (library harvest ``VennerLubrecht2000_test_data.csv``, cases RC-VennerLubrecht2000-01, -02).
``VennerBos1994_circular_M50.csv``: Table 3 (M 50, L 10) and the text values (harvest ``VennerBos1994_test_data.csv``,
tag ``studies-pre-sweep``). Column ``n_x`` is the number of SlipPY nodes along the rolling axis with the same ``dX``:
VL2000 counts intervals (``128 x 128``, ``n_x = 129``), VB 1994 counts nodes (``129 x 129``).
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import read_records_csv

__all__ = ["PUBLISHED", "rows", "films", "printed"]

PUBLISHED = Path(__file__).with_name("published")
_TEXT = ("source", "table", "case", "viscosity", "density", "quantity", "note")


def rows(key: str) -> list[dict]:
    """The rows of ``published/<key>.csv``."""
    return read_records_csv(PUBLISHED / f"{key}.csv", text_fields=_TEXT)


def films(key: str, *, case: str, density: str) -> dict[tuple[int, str], float]:
    """``{(n_x, "H_c" | "H_m"): value}`` of one case and density law (``"D-H"`` or ``"incompressible"``) as printed.

    Rows whose note says "misprint" are left out (LP-05).
    """
    return {(int(r["n_x"]), r["quantity"]): r["value"] for r in rows(key)
            if r["case"] == case and r["density"] == density and r["quantity"] in ("H_c", "H_m")
            and "misprint" not in r["note"].lower()}


def printed(key: str, *, case: str, quantity: str) -> float:
    """The one printed value of ``quantity`` (an input such as ``alpha_bar``, ``p_h``) of ``case``."""
    got = [r["value"] for r in rows(key) if r["case"] == case and r["quantity"] == quantity]
    if len(got) != 1:
        raise KeyError(f"{key}: {case!r} / {quantity!r} matched {len(got)} rows")
    return got[0]
