"""The published rows v304 knows (``published/*.csv``, slim copies of the vault harvest rows with their pages).

``VennerLubrecht2000_circular_M20.csv``: Venner and Lubrecht 2000 case 1 (M 20, L 10, Roelands + Dowson-Higginson), Table 6.14 grids
32 x 32 to 512 x 512 and the printed inputs (library harvest ``VennerLubrecht2000_test_data.csv``). ``VennerBos1994_line.csv``:
Venner and Bos 1994 Table 1 (M 20, L 10, line, levels 5-12) and the printed inputs. Column ``n_x`` is the node count with the same ``dX``
as SlipPY (VL2000 counts intervals: ``512 x 512`` is ``n_x`` 513). The D-H ``H_m`` of VB level 6 is an apparent misprint and is not offered
(LP-05).
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import read_records_csv

__all__ = ["PUBLISHED", "rows", "films"]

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
