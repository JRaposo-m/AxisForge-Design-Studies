"""Figures of the cylindrical roller family (README section 7): records in, PNG out through ``studies/outputs``.

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``).
"""
from __future__ import annotations

from pathlib import Path

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r03_load_zone import sjovall_integrals

from .._base import Family
from ..master import jr_line

FIGURES = {"N0": ("F3",)}


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """N0: F3, ``J_r`` against eps by ``F_r`` between the point (n = 1.5) and line (10/9, 1.1) curves of Eq. 7.20."""
    tag = f"{fam.name}_{lv}"
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in out["judge"] if k["judged"]]
    for n, label in ((1.5, "1.5"), (fam.n, "10/9"), (1.1, "1.1")):     # point, Eq. 7.9, Table 7.1
        recs += jr_line(n, f"Eq. 7.20, n = {label}")
    return [plots.load_zone_sweep(recs, Path(fig_dir), "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                  panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                  limits={"J_r": sjovall_integrals(0.5, n=fam.n)["J_r"]}, variant=f"jr_curve_{tag}",
                                  caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r); "
                                          "Harris Eq. 7.22")]
