"""Figures of the deep groove family (README section 7): records in, PNG out through ``studies/outputs`` (D-0036).

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``). Values in captions come
from the records (review F4.7). AxisForge always puts a ball on the load line: every AxisForge point is at
phase 0 (review F1.1); N2 varies the phase with r03.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import numpy as np
from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness
from scipy.optimize import brentq

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r03_load_zone import sjovall_integrals

from .._base import Family
from ..common import E_MPA, E_STAR, NU
from ..master import cp_hertz, jr_line, s_hat_master
from .inputs import N0_FIGURE_FR_N, N0_FIGURE_S_UM

FIGURES = {"N0": ("F0", "F1", "F2", "F3"), "N1": ("F4a", "F4b", "F5", "F6"), "N2": ("F7", "F8", "F9"),
           "N3": ("F10",)}
F_GROOVE = 0.52   # r_i = r_e = f D_w, the AxisForge deep groove family (inputs.py)


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """The figures of level ``lv`` (``FIGURES``) from the records of ``results.run_level``."""
    return {"N0": _n0, "N1": _n1, "N2": _n2, "N3": _n3}[lv](fam, lv, out, Path(fig_dir))


def colours_by(values, cmap: str = "viridis", fmt=str) -> dict:
    """``fmt(value) -> colour``: a sequential colour map over the sorted distinct ``values`` (series by Z)."""
    vals = sorted(set(values))
    cm = matplotlib.colormaps[cmap]
    return {fmt(v): cm(0.9 * i / max(len(vals) - 1, 1)) for i, v in enumerate(vals)}


def _n0(fam, lv, out, fig_dir):
    """F0 ring displacement, F1 load field, F2 polar element loads (base load), F3 J_r(eps) by F_r."""
    cases, elements, judged = out["cases"], out["elements"], out["judge"]
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in cases if "epsilon" in c]
    pick = {c["s_um"]: c for c in ok if c["Fr_N"] == N0_FIGURE_FR_N and c["s_um"] in N0_FIGURE_S_UM}
    s_lo, s_mid, _ = N0_FIGURE_S_UM
    c = pick[s_mid]
    name = f"{c['envelope']}-like, Z = {c['Z']}, F_r = {c['Fr_N'] / 1e3:g} kN"
    figs.append(plots.ring_displacement({"s_um": c["s_um"], "delta_r_um": c["delta_r_um"],
                                         "psi_l_deg": c["psi_l_deg"]}, fig_dir, "F0_s001", variant=tag,
                                        caption=f"{name}, AxisForge"))
    recs = []
    for s in (s_lo, s_mid):
        c, panel = pick[s], f"s = {s:.0f} um"
        recs += [{"panel": panel, "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
                 for e in elements if e["Fr_N"] == N0_FIGURE_FR_N and e["s_um"] == s]
        for p in np.linspace(-c["psi_l_deg"], c["psi_l_deg"], 61):
            q = c["Q_max_N"] * max(0.0, 1.0 - (1.0 - math.cos(math.radians(p))) / (2.0 * c["epsilon"])) ** fam.n
            recs.append({"panel": panel, "source": "r03 Eq. 7.15", "phi_deg": float(p), "Q_N": q})
        recs.append({"panel": panel, "source": "meta", "epsilon": c["epsilon"], "psi_l_deg": c["psi_l_deg"],
                     "Q_max_N": c["Q_max_N"], "s_um": s})
    figs.append(plots.load_field(recs, fig_dir, "F1_s001", variant=tag,
                                 caption=f"{name}; balls AxisForge (phase 0), field Harris Eq. 7.15"))
    recs = [{"series": f"s = {e['s_um']:.0f} um", "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
            for e in elements if e["Fr_N"] == N0_FIGURE_FR_N and e["s_um"] in pick]
    figs.append(plots.element_loads(recs, fig_dir, "F2_s001", polar=True, marks_deg=(0.0,), connect=False,
                                    theta_zero="S", variant=f"clearance_{tag}",
                                    caption=f"{name}; phi local, 0 on the load line (down, as F1; R-003), "
                                            "counter-clockwise; dash-dot: F_r; one marker per ball"))
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in judged if k["judged"]]
    recs += jr_line(fam.n, f"Eq. 7.20, n = {fam.n:g}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": round(sjovall_integrals(0.5, n=fam.n)["J_r"], 4)},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, "
                                              "phase 0); Harris Eq. 7.22"))
    return figs


def _master_line(n: float, eps_lo: float = 0.005) -> list[dict]:
    """The continuous master curve of D2 on ``eps`` in [eps_lo, 0.499] (zero clearance excluded: log axis):
    ``eps``, ``St / 5`` and, per point, ``s_hat`` and ``St = 1 / J_r``."""
    out = []
    for e in np.linspace(eps_lo, 0.499, 300):
        sh, st = s_hat_master(float(e), n=n), 1.0 / sjovall_integrals(float(e), n=n)["J_r"]
        out.append({"s_hat": sh, "quantity": "epsilon", "y": float(e), "series": "master curve D2",
                    "source": "r03 Eq. 7.20", "St": st})
        out.append({"s_hat": sh, "quantity": "St5", "y": st / 5.0, "series": "master curve D2",
                    "source": "r03 Eq. 7.20", "St": st})
    return out


def s_hat_at_st(st: float, n: float) -> float:
    """``s_hat`` on the continuous master curve where ``St = 1 / J_r(eps) = st`` (A1 boundary: 5 -> 1.32)."""
    return s_hat_master(brentq(lambda e: 1.0 / sjovall_integrals(e, n=n)["J_r"] - st, 1e-6, 0.5 - 1e-9), n=n)


def _cp_lines(gammas) -> list[dict]:
    """``cp_tilde(gamma)`` of AxisForge (ISO/TS 16281 Eq. (11), ``PointContactStiffness``) and of exact Hertz (r02,
    ``master.cp_hertz``); ``D_w = 1`` mm, ``r_i = r_e = 0.52 D_w``, steel of ``common``."""
    recs = []
    for g in gammas:
        k = PointContactStiffness(1.0, 1.0 / g, g, F_GROOVE, F_GROOVE, 0.0, E_MPA, E_MPA, NU, NU)
        recs.append({"gamma": g, "cp_tilde": k.cp / E_STAR, "source": "AxisForge c_p, ISO/TS 16281 Eq. (11)"})
        recs.append({"gamma": g, "cp_tilde": cp_hertz(1.0, float(g), F_GROOVE, F_GROOVE, E_MPA, NU) / E_STAR,
                     "source": "exact Hertz, r02"})
    return recs


def _n1(fam, lv, out, fig_dir):
    """F4a master curve and residual by Z; F4b St / 5 and the plane (s_hat, k) with the rule boundaries;
    F5 J_r(eps) by Z; F6 cp_tilde(gamma), relative."""
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in out["cases"] if "epsilon" in c and math.isfinite(c["epsilon"])]
    pos = [c for c in ok if c["s_hat"] > 0.0]                       # s = 0 (eps = 0.5) has no place on a log axis
    resid = {k["case_id"]: k["R2_eps_minus_master"] for k in out["judge"] if k.get("judged")}
    by_z = colours_by([c["Z"] for c in ok], fmt=lambda z: f"Z = {z}")
    line = _master_line(fam.n)
    xlim = (0.8 * min(c["s_hat"] for c in pos), 1.25 * max(c["s_hat"] for c in pos))
    sh5 = s_hat_at_st(5.0, fam.n)
    # F4a: eps(s_hat) by Z and the residual to the continuous curve
    recs = [r for r in line if r["quantity"] == "epsilon"]
    for c in sorted(pos, key=lambda c: c["Z"]):
        recs += [{"s_hat": c["s_hat"], "quantity": "epsilon", "y": c["epsilon"], "series": f"Z = {c['Z']}",
                  "source": "AxisForge"},
                 {"s_hat": c["s_hat"], "quantity": "resid", "y": resid[c["case_id"]], "series": f"Z = {c['Z']}",
                  "source": "AxisForge"}]
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F4a_s001", variant=f"master_{tag}", log_x=True, x_lim=xlim, x="s_hat",
        x_label=r"$\hat s = (s/2)/\delta^*$", y_lim={"epsilon": (0.0, 0.62)}, limits={"epsilon": 0.5, "resid": 0.0},
        panels={"epsilon": r"$\varepsilon$", "resid": r"$\varepsilon - \varepsilon_{cont}(\hat s)$"},
        colours=by_z, markersize=2.0,
        caption=f"(a) {fam.name} {lv}: all {len(pos)} runs with s > 0 ({len(ok) - len(pos)} more at s = 0), "
                r"by Z, phase 0; line $\hat s^{-n} = (2\varepsilon/(1-2\varepsilon))^n J_r$ (D2)"))
    # F4b: St / 5 against s_hat (A1), and the plane (s_hat, k) with A1, A2, A4
    c_over_c0 = [c["C_iso281_N"] / c["C0_N"] for c in ok]
    recs = [r for r in line if r["quantity"] == "St5"]
    recs += [{"s_hat": r["s_hat"], "quantity": "k", "y": 1.0 / r["St"], "series": "A4 boundary k St = 5",
              "source": "r03 Eq. 7.20"} for r in line if r["quantity"] == "St5"]
    def combo(c):
        return f"fires {c['rules_failed'].replace(';', '+')}" if c["rules_failed"] else "no rule fires"
    pos_sorted = sorted(pos, key=lambda c: (c["rules_failed"].count(";"), c["rules_failed"]))
    for c in pos_sorted:
        recs += [{"s_hat": c["s_hat"], "quantity": "St5", "y": c["St_over_5"], "series": combo(c),
                  "source": "AxisForge"},
                 {"s_hat": c["s_hat"], "quantity": "k", "y": c["k"], "series": combo(c), "source": "AxisForge"}]
    tab = matplotlib.colormaps["tab10"]
    by_rules = {"master curve D2": "k", "A4 boundary k St = 5": "k",
                **{s: tab(i % 10) for i, s in enumerate(dict.fromkeys(combo(c) for c in pos_sorted))}}
    st5_max = max(c["St_over_5"] for c in pos)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F4b_s001", variant=f"limits_{tag}", log_x=True, x_lim=xlim, x="s_hat",
        x_label=r"$\hat s = (s/2)/\delta^*$", log_y=("k",), limits={"St5": 1.0}, markersize=2.0,
        y_lim={"St5": (0.8, 1.1 * st5_max)}, colours=by_rules,
        x_marks={rf"A1: $\hat s$ = {sh5:.2f}": sh5},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, 1.1 * st5_max)},
                 "k": {f"A2: k < 0.01 C/C0 ({min(c_over_c0):.2f}-{max(c_over_c0):.2f})":
                       (0.01 * min(c_over_c0), 0.01 * max(c_over_c0))}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$", "k": r"$k = F_r / C_0$"},
        caption=f"(b) {fam.name} {lv}: {len(pos)} runs (s > 0, phase 0) by all fired rules. A1: St = 5 on the\n"
                "continuous curve; A2: band over C/C0; A4: line k = 5 / St; A3 (N_zone) is not a line here"))
    recs = [{"epsilon": c["epsilon"], "quantity": "J_r", "y": c["J_r"], "series": f"Z = {c['Z']}",
             "source": "AxisForge"} for c in sorted(ok, key=lambda c: c["Z"])] + jr_line(fam.n, f"Eq. 7.20, n = {fam.n:g}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F5_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": round(sjovall_integrals(0.5, n=fam.n)["J_r"], 4)},
                                      colours=by_z, markersize=2.0, variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: series by ball count Z (phase 0: a ball on the "
                                              "load line); line Harris Eq. 7.20; plateaus 1/Z: one ball loaded"))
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
                                              rf"$\tilde c_p = c_p/(E^* D_w^{{1/2}})$, mean {mean:.4f}; f = 0.52; "
                                              "the spread along gamma within one envelope is the clearance, "
                                              r"through AxisForge's $\cos\alpha_0$ (free contact angle)"))
    return figs


def _n3(fam, lv, out, fig_dir):
    """F10 cp_tilde against the groove conformity f, relative to f_i = f_e = 0.52, at the gamma of the 6210-like."""
    table = out["tables"]["s001_N3_conformity"]
    g = sorted({r["gamma"] for r in table}, key=lambda x: abs(x - 12.7 / 70.0))[0]
    rows = [r for r in table if r["gamma"] == g]
    ref = next(r["cp_tilde_r02"] for r in rows if r["f_i"] == 0.52 and r["f_e"] == 0.52)
    cuts = {"f_i = f_e = f": lambda r: r["f_i"] == r["f_e"], "f_i = f, f_e = 0.52": lambda r: r["f_e"] == 0.52,
            "f_i = 0.52, f_e = f": lambda r: r["f_i"] == 0.52}
    recs = []
    for name, keep in cuts.items():
        for r in filter(keep, rows):
            f = r["f_i"] if name != "f_i = 0.52, f_e = f" else r["f_e"]
            recs += [{"f": f, "quantity": "cp", "y": 100.0 * (r["cp_tilde_r02"] / ref - 1.0), "series": name,
                      "source": "exact Hertz, r02"},
                     {"f": f, "quantity": "cp", "y": 100.0 * (r["cp_tilde_axisforge"] / ref - 1.0), "series": name,
                      "source": "AxisForge"}]
    return [plots.load_zone_sweep(
        recs, fig_dir, "F10_s001", variant=f"conformity_{fam.name}_{lv}", x="f", x_label=r"groove conformity $f = r / D_w$",
        panels={"cp": r"$\tilde c_p / \tilde c_p(0.52, 0.52) - 1$ [%]"}, limits={"cp": 0.0}, x_marks={"AxisForge family": 0.52},
        caption=f"N3, analytical: gamma = {g:.4f} (6210-like); lines exact Hertz (r02), markers AxisForge Eq. (11); "
                "f moves a case along\nthe master curve eps(s_hat) through cp (delta*), it does not change the curve "
                "(D2); not run in AxisForge (family fixes f = 0.52)")]


def _n2(fam, lv, out, fig_dir):
    """F7 St(s_hat) over the phase by Z (2-DOF ring) and the 1-DOF error; F8 J_r,disc / J_r,cont - 1 against N_zone,
    band over the phase by Z, AxisForge N1 points; F9 St / 5 on s_hat with the N2c AxisForge cases."""
    tag, figs, t = f"{fam.name}_{lv}", [], out["tables"]
    sweep, bnd, af, lims = t["s001_N2a_phase"], t["s001_N2b_band"], t["s001_N2b_axisforge"], t["s001_N2b_limits"]
    cont = "continuous Eq. 7.20"
    zs = sorted({r["Z"] for r in sweep})
    by_z = {cont: "k", **colours_by(zs, fmt=lambda z: f"Z = {z}")}
    recs = []
    for Z in zs:
        for sh in sorted({r["s_hat"] for r in sweep}):
            rows = [r for r in sweep if r["Z"] == Z and r["s_hat"] == sh]
            for src, f in (("max over phase", max), ("min over phase", min)):
                recs.append({"s_hat": sh, "quantity": "St", "y": f(r["St_2dof"] for r in rows), "series": f"Z = {Z}",
                             "source": src})
            recs.append({"s_hat": sh, "quantity": "err", "series": f"Z = {Z}", "source": "max over phase",
                         "y": 100.0 * max(abs(r["St"] / r["St_2dof"] - 1.0) for r in rows)})
    line = [r for r in _master_line(fam.n, eps_lo=0.02) if r["quantity"] == "St5"]
    recs = [{"s_hat": r["s_hat"], "quantity": "St", "y": r["St"], "series": cont, "source": "r03"} for r in line] + recs
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F7_s001", variant=f"phase_{tag}", x="s_hat", x_label=r"$\hat s = (s/2)/\delta^*$",
        log_x=True, colours=by_z, x_lim=(min(r["s_hat"] for r in sweep), max(r["s_hat"] for r in sweep)),
        y_lim={"St": (3.0, 1.05 * max(r["St_2dof"] for r in sweep))},
        panels={"St": r"$St = Z Q_{max} / F_r$ (2-DOF ring)", "err": r"$|St_{1DOF}/St_{2DOF} - 1|$ [%]"},
        caption=f"N2a, r03: ball set rotated by psi_0 in [0, pi/Z] ({len(sweep) // len(zs) // len({r['s_hat'] for r in sweep})}"
                " phases); dashed max (phase 0), dotted min over the phase;\nlower: error of the 1-DOF ring "
                "(displacement along the load line, D1 H6) off the symmetric phases"))
    zb = (6, 9, 12, 20, 30)                         # drawn; the limits use every Z of the band (N2_Z_BAND)
    by_zb = {"AxisForge N1 (phase 0)": "0.5", **colours_by(zb, fmt=lambda z: f"Z = {z}")}
    recs = [{"N_zone": a["N_zone"], "quantity": "dev", "y": 100.0 * a["R1"], "series": "AxisForge N1 (phase 0)",
             "source": "AxisForge"} for a in af]
    for r in (r for r in bnd if r["Z"] in zb):
        recs += [{"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r["dev_max"], "series": f"Z = {r['Z']}",
                  "source": "max over phase"},
                 {"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r["dev_min"], "series": f"Z = {r['Z']}",
                  "source": "min over phase"}]
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F8_s001", variant=f"band_{tag}", x="N_zone", x_label=r"$N_{zone} = Z \psi_l / \pi$",
        colours=by_zb, markersize=1.5, y_lim={"dev": (-30.0, 30.0)}, limits={"dev": 0.0},
        x_marks={f"{r['tol']:.0%}: {r['N_zone_limit']:.2f}": r["N_zone_limit"] for r in lims
                 if math.isfinite(r["N_zone_limit"])},
        panels={"dev": r"$J_{r,disc} / J_{r,cont} - 1$ [%]"},
        caption=f"N2b, r03 1-DOF ring at fixed eps, band over the phase, Z {', '.join(map(str, zb))} ({len(zb)} of the "
                f"{len({r['Z'] for r in bnd})} Z values; dashed max, dotted min);\ngrey: {len(af)} AxisForge N1 runs "
                "(phase 0); vertical: N_zone above which every phase and Z stays within the tolerance (A3: 5 %)"))
    st5 = [r for r in line]
    recs = [{"s_hat": r["s_hat"], "quantity": "St5", "y": r["y"], "series": cont, "source": "r03"} for r in st5]
    for sh in sorted({r["s_hat"] for r in sweep}):
        rows = [r for r in sweep if r["s_hat"] == sh]
        for src, f in (("max over phase and Z", max), ("min over phase and Z", min)):
            recs.append({"s_hat": sh, "quantity": "St5", "y": f(r["St_2dof"] for r in rows) / 5.0,
                         "series": "r03, Z 6-12", "source": src})
    cases = [c for c in out["cases"] if c.get("s_hat", 0.0) > 0.0]
    envs = list(dict.fromkeys(c["envelope"] for c in cases))
    recs += [{"s_hat": c["s_hat"], "quantity": "St5", "y": c["St_over_5"], "series": c["envelope"],
              "source": "AxisForge"} for c in cases]
    top = max(r["y"] for r in recs if r["quantity"] == "St5" and r["s_hat"] <= max(c["s_hat"] for c in cases))
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F9_s001", variant=f"st5_{tag}", x="s_hat", x_label=r"$\hat s = (s/2)/\delta^*$",
        log_x=True, limits={"St5": 1.0}, colours={cont: "k", "r03, Z 6-12": "0.4"},
        x_lim=(0.8 * min(c["s_hat"] for c in cases), 1.25 * max(c["s_hat"] for c in cases)),
        y_lim={"St5": (0.75, 1.05 * top)},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, 1.05 * top)}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$"},
        caption=f"N2c: {len(cases)} AxisForge runs (phase 0), {len(envs)} envelopes (ASSUMED Z, D_w), clearance "
                "groups C2-C5 at both limits,\nP/C 0.02-0.2; grey: r03 range over phase and Z 6-12 (2-DOF)"))
    return figs
