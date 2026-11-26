"""Figures of the deep groove family (README section 7): records in, PNG out through ``studies/outputs`` (D-0036).

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.r00_analytical_references.r03_load_zone import sjovall_integrals

from .._base import Family
from ..application import RULES
from ..common import E_MPA, E_PRIME, NU
from ..master import jr_line, s_hat_master

FIGURES = {"N0": ("F0", "F1", "F2", "F3"), "N1": ("F4a", "F4b", "F5", "F6")}
F_GROOVE = 0.52   # r_i = r_e = f D_w, the AxisForge deep groove family (inputs.py)


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """The figures of level ``lv`` (``FIGURES``) from the records of ``results.run_level``."""
    return {"N0": _n0, "N1": _n1}[lv](fam, lv, out, Path(fig_dir))


def _n0(fam, lv, out, fig_dir):
    """F0 ring displacement, F1 load field, F2 polar element loads (base load 5 kN), F3 J_r(eps) by F_r."""
    cases, elements, judged = out["cases"], out["elements"], out["judge"]
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in cases if "epsilon" in c]
    base = [c for c in ok if c["Fr_N"] == 5_000.0]
    pick = {c["s_um"]: c for c in base if c["s_um"] in (0.0, 40.0, 120.0)}
    c = pick[40.0]
    figs.append(plots.ring_displacement({"s_um": c["s_um"], "delta_r_um": c["delta_r_um"],
                                         "psi_l_deg": c["psi_l_deg"]}, fig_dir, "F0_s001", variant=tag,
                                        caption=f"6210-like, Z = {c['Z']}, F_r = {c['Fr_N']:.0f} N, AxisForge"))
    recs = []
    for s in (0.0, 40.0):
        c, panel = pick[s], f"s = {s:.0f} um"
        recs += [{"panel": panel, "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
                 for e in elements if e["Fr_N"] == 5_000.0 and e["s_um"] == s]
        for p in np.linspace(-c["psi_l_deg"], c["psi_l_deg"], 61):
            q = c["Q_max_N"] * max(0.0, 1.0 - (1.0 - math.cos(math.radians(p))) / (2.0 * c["epsilon"])) ** 1.5
            recs.append({"panel": panel, "source": "r03 Eq. 7.15", "phi_deg": float(p), "Q_N": q})
        recs.append({"panel": panel, "source": "meta", "epsilon": c["epsilon"], "psi_l_deg": c["psi_l_deg"],
                     "Q_max_N": c["Q_max_N"], "s_um": s})
    figs.append(plots.load_field(recs, fig_dir, "F1_s001", variant=tag,
                                 caption="6210-like, Z = 9, F_r = 5 kN; balls AxisForge, field Harris Eq. 7.15"))
    recs = [{"series": f"s = {e['s_um']:.0f} um", "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
            for e in elements if e["Fr_N"] == 5_000.0 and e["s_um"] in pick]
    figs.append(plots.element_loads(recs, fig_dir, "F2_s001", polar=True, marks_deg=(0.0,),
                                    variant=f"clearance_{tag}",
                                    caption="6210-like, Z = 9, F_r = 5 kN; phi local, 0 on the load line (R-003)"
                                            "; dash-dot: F_r"))
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in judged if k["judged"]]
    recs += jr_line(fam.n, f"Eq. 7.20, n = {fam.n:g}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": sjovall_integrals(0.5, n=fam.n)["J_r"]},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r); "
                                              "Harris Eq. 7.22"))
    return figs


def _master_line(n: float) -> list[dict]:
    """The continuous master curve of D2, ``eps`` 0.005..0.5 (zero clearance excluded: log axis)."""
    return [{"s_hat": s_hat_master(float(e), n=n), "quantity": "epsilon", "y": float(e), "series": "master curve D2",
             "source": "r03 Eq. 7.20"} for e in np.linspace(0.005, 0.499, 300)]


def _cp_lines(gammas) -> list[dict]:
    """``cp_tilde(gamma)`` of AxisForge (ISO/TS 16281 Eq. (11), ``PointContactStiffness``) and of exact Hertz (r02).

    ``D_w = 1`` mm, ``r_i = r_e = 0.52 D_w``, steel of ``common``. Hertz: r02 ``hertz`` (SlipPY ``hertz_full``;
    Johnson 1985 Sec. 4.2) of the ball on each raceway, the rolling-direction raceway radii ``D_w (1 - gamma) /
    (2 gamma)`` (inner, convex) and ``-D_w (1 + gamma) / (2 gamma)`` (outer, concave), the groove radii concave;
    ``cp = Q / (delta_i + delta_e)^1.5`` (ISO Eq. (10), the two approaches in series).
    """
    recs = []
    for g in gammas:
        k = PointContactStiffness(1.0, 1.0 / g, g, F_GROOVE, F_GROOVE, 0.0, E_MPA, E_MPA, NU, NU)
        recs.append({"gamma": g, "cp_tilde": k.cp / E_PRIME, "source": "AxisForge c_p, ISO/TS 16281 Eq. (11)"})
        Q, r_ball = 1.0, 0.5e-3
        d = sum(hertz((r_ball, r_ball), (r_roll, -F_GROOVE * 1e-3), E_MPA * 1e6, NU, Q).delta_m
                for r_roll in (1e-3 * (1 - g) / (2 * g), -1e-3 * (1 + g) / (2 * g)))
        recs.append({"gamma": g, "cp_tilde": Q / (1e3 * d) ** 1.5 / E_PRIME, "source": "exact Hertz, r02"})
    return recs


def _n1(fam, lv, out, fig_dir):
    """F4a / F4b master curve, correct / misapplied; F5 J_r(eps) by Z; F6 cp_tilde(gamma), relative."""
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in out["cases"] if "epsilon" in c and math.isfinite(c["epsilon"])]
    pos = [c for c in ok if c["s_hat"] > 0.0]                       # s = 0 (eps = 0.5) has no place on a log axis
    names = {r.id: f"{r.id} {r.name}" for r in RULES}
    # F4a and F4b: the same line (first series: same colour) and the same fixed limits
    line = _master_line(fam.n)
    lims = dict(log_x=True, x_lim=(0.8 * min(c["s_hat"] for c in pos), 1.25 * max(c["s_hat"] for c in pos)),
                y_lim={"epsilon": (0.0, 0.62)}, limits={"epsilon": 0.5}, x="s_hat",
                x_label=r"$\hat s = (s/2)/\delta^*$", panels={"epsilon": r"$\varepsilon$"})
    good = [c for c in pos if c["correct"]]
    recs = line + [{"s_hat": c["s_hat"], "quantity": "epsilon", "y": c["epsilon"], "series": "correct application",
                    "source": "AxisForge"} for c in good]
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F4a_s001", variant=f"master_correct_{tag}", **lims,
                                      caption=f"(a) {fam.name} {lv}: {len(good)} runs where no rule A1-A4 fires "
                                              f"({sum(c['correct'] for c in ok) - len(good)} more at s = 0); line: "
                                              r"$\hat s^{-n} = (2\varepsilon/(1-2\varepsilon))^n J_r$"))
    bad = sorted((c for c in pos if not c["correct"]), key=lambda c: c["first_rule"])
    recs = line + [{"s_hat": c["s_hat"], "quantity": "epsilon", "y": c["epsilon"], "series": names[c["first_rule"]],
                    "source": "AxisForge"} for c in bad]
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F4b_s001", variant=f"master_misapplied_{tag}", **lims,
                                      caption=f"(b) {fam.name} {lv}: {len(bad)} runs where a rule fires "
                                              f"({sum(not c['correct'] for c in ok) - len(bad)} more at s = 0), "
                                              "marker by the first rule that fires; same axes as (a)"))
    recs = [{"epsilon": c["epsilon"], "quantity": "J_r", "y": c["J_r"], "series": f"Z = {c['Z']}",
             "source": "AxisForge"} for c in sorted(ok, key=lambda c: c["Z"])] + jr_line(fam.n, f"Eq. 7.20, n = {fam.n:g}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F5_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": sjovall_integrals(0.5, n=fam.n)["J_r"]},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: series by ball count Z; line Harris Eq. 7.20"))
    pts = {(c["envelope"], c["Dw_mm"], c["Z"], c["gamma_af"]): c for c in ok}
    mean = float(np.mean([c["cp_tilde"] for c in pts.values()]))
    gs = [c["gamma_af"] for c in pts.values()]
    recs = [{"gamma": c["gamma_af"], "quantity": "cp", "y": 100.0 * (c["cp_tilde"] / mean - 1.0),
             "series": c["envelope"], "source": "AxisForge"} for c in pts.values()]
    recs += [{"gamma": r["gamma"], "quantity": "cp", "y": 100.0 * (r["cp_tilde"] / mean - 1.0), "series": r["source"],
              "source": "fine gamma grid"} for r in _cp_lines(np.linspace(min(gs), max(gs), 40))]
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F6_s001", x="gamma",
                                      x_label=r"$\gamma = D_w \cos\alpha_0 / D_{pw}$",
                                      panels={"cp": r"$\tilde c_p / \overline{\tilde c_p} - 1$ [%]"},
                                      variant=f"cp_gamma_{tag}",
                                      caption=f"{fam.name} {lv}: one point per geometry and clearance; "
                                              rf"$\tilde c_p = c_p/(E' D_w^{{1/2}})$, mean {mean:.4f}; f = 0.52"))
    return figs
