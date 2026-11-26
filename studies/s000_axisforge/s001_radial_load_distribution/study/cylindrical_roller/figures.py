"""Figures of the cylindrical roller family (README section 7): records in, PNG out through ``studies/outputs``.

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r03_load_zone import sjovall_integrals

from .._base import Family
from ..master import jr_line

FIGURES = {"N0": ("F3",)}


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """N0: F3, ``J_r`` against eps by ``F_r`` with the point (n = 1.5) and line (n = 1.1) curves of Eq. 7.20.

    One line curve: ``n = 1.1`` (Table 7.1, D4); ``n = 10/9`` (Eq. 7.9) differs from it by at most 0.2 % (caption).
    """
    tag = f"{fam.name}_{lv}"
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in out["judge"] if k["judged"]]
    for n, label in ((1.5, "1.5 (point)"), (1.1, "1.1 (line)")):
        recs += jr_line(n, f"Eq. 7.20, n = {label}")
    eps = np.linspace(0.01, 0.5, 50)
    d = max(abs(sjovall_integrals(e, n=10 / 9)["J_r"] / sjovall_integrals(e, n=1.1)["J_r"] - 1.0) for e in eps)
    return [plots.load_zone_sweep(recs, Path(fig_dir), "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                  panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                  limits={"J_r": round(sjovall_integrals(0.5, n=1.1)["J_r"], 4)},
                                  variant=f"jr_curve_{tag}",
                                  caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, phase 0); "
                                          f"Harris Eq. 7.22; n = 10/9 differs from n = 1.1 by at most {d:.1%}")]
