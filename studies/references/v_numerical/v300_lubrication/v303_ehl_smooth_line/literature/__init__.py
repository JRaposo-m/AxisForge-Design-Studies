"""The published rows v303 knows (``published/VennerBos1994_line.csv``, a slim copy of the vault harvest rows with their pages).

Venner and Bos (1994) Table 1 (M 20, L 10, line contact; levels 5-12, ``n_x`` 225 to 28673, Dowson-Higginson and incompressible) and
the printed inputs and text values of p. 152-157 (harvest ``VennerBos1994_test_data.csv``, tag ``studies-pre-sweep``). Column ``n_x``
is the node count of the book's level (the same ``dX`` as SlipPY's ``n_x``). The D-H ``H_m`` of level 6 (7.928e-2) is an apparent
misprint (it breaks the monotone sequence) and is not offered (LP-05).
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
