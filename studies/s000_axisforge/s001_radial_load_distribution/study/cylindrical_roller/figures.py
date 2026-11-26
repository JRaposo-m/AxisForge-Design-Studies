"""Figures of the cylindrical roller family (README section 7): records in, PNG out through ``studies/outputs``.

Nothing is drawn here; every file name starts with its README figure id (``FIGURES``). Values in captions come from
the records. Every AxisForge point is at phase 0 (a roller on the load line).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
import matplotlib

from studies.r00_analytical_references.r03_load_zone import (K_LIGHT_ROLLER, n_eff_roller, ring_roller,
                                                              sjovall_integrals, stribeck_constant)

from .._base import Family
from ..deep_groove.figures import colours_by
from ..master import eps_master, jr_line

FIGURES = {"N0": ("F3", "F11", "F12"), "N1": ("F13", "F14", "F15"), "N2": ("F16", "F17", "F18")}
CONT = "continuous lamina model (D5)"
N_LIGHT, N_HEAVY = 29 / 18, 10 / 9


def figures(fam: Family, lv: str, out: dict, fig_dir: Path) -> list[Path]:
    """The figures of level ``lv`` (``FIGURES``) from the records of ``results.run_level``."""
    return {"N0": _n0, "N1": _n1, "N2": _n2}[lv](fam, lv, out, Path(fig_dir))


def _flat(name: str, quantity: str, x: str, xs, y: float) -> list[dict]:
    """A horizontal reference line as records (a limit value drawn over the range ``xs`` of the sweep)."""
    return [{x: float(v), "quantity": quantity, "y": y, "series": name, "source": "limit"} for v in xs]


def _n0(fam, lv, out, fig_dir):
    """F3 J_r(eps) by F_r; F11 n_eff(u) of one roller; F12 St(s = 0) against k."""
    tag, figs = f"{fam.name}_{lv}", []
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in out["judge"] if k["judged"]]
    for n, label in ((N_LIGHT, "29/18 (light limit)"), (N_HEAVY, "10/9 (heavy limit)")):
        recs += jr_line(n, f"Eq. 7.20, n = {label}")
    figs.append(plots.load_zone_sweep(recs, fig_dir, "F3_s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": round(sjovall_integrals(0.5, n=N_HEAVY)["J_r"], 4)},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, phase 0); "
                                              "Harris Eq. 7.22; the roller law lies between the two limits of D5 "
                                              "(n = 29/18 light, 10/9 heavy), the curves are bounds, not judges"))
    # F11: n_eff(u)
    law = out["tables"]["s001_roller_law"]
    zero = sorted((k for k in out["judge"] if k.get("judged") and k["s_um"] == 0.0), key=lambda k: k["Fr_N"])
    uu = np.geomspace(0.01, 100.0, 120)
    recs = [{"u": float(u), "quantity": "n", "y": n_eff_roller(float(u)), "series": CONT, "source": "r03"} for u in uu]
    for name, y in ((f"29/18 = {N_LIGHT:.3f} (light limit)", N_LIGHT), ("1.5 (ball)", 1.5),
                    (f"10/9 = {N_HEAVY:.3f} (heavy limit, ISO Eq. (34))", N_HEAVY)):
        recs += _flat(name, "n", "u", uu[[0, -1]], y)
    recs += [{"u": r["u"], "quantity": "n", "y": r["n_eff_lamina"], "series": "AxisForge law, 40 laminae",
              "source": "AxisForge"} for r in law if 0.01 <= r["u"] <= 100.0]
    recs += [{"u": k["u_max"], "quantity": "n", "y": k["n_eff_lamina"], "series": "most loaded roller, s = 0",
              "source": "AxisForge"} for k in zero]
    pts = "; ".join(f"{k['Fr_N'] / 1e3:g} kN: u {k['u_max']:.3f}, {k['n_eff']:.3f}" for k in zero)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F11_s001", variant=f"n_eff_{tag}", x="u", log_x=True,
        x_label=r"$u = \delta / \delta_p$,  $\delta_p = 0.0007\,D_{we}$", y_lim={"n": (1.05, 1.70)},
        panels={"n": r"$n_{eff} = d\ln Q / d\ln\delta$"}, markersize=2.5,
        colours={CONT: "k", f"29/18 = {N_LIGHT:.3f} (light limit)": "0.45", "1.5 (ball)": "0.65",
                 f"10/9 = {N_HEAVY:.3f} (heavy limit, ISO Eq. (34))": "0.45",
                 "AxisForge law, 40 laminae": "tab:blue", "most loaded roller, s = 0": "tab:red"},
        caption=f"{fam.name} {lv}: one roller, ISO/TS 16281 Eqs (36), (41), (42); line r03 n_eff(u) = u Phi'/Phi; markers "
                "AxisForge law, finite difference\n(ripple of the 40 laminae); continuous n_eff at the most loaded "
                f"roller: {pts}"))
    # F12: St(s = 0) against k
    st = out["tables"]["s001_N0_St_zero_k"]
    ks = [r["k"] for r in st]
    recs = [{"k": r["k"], "quantity": "St", "y": r["St_cont"], "series": CONT, "source": "r03 ring"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_phase_half"], "series": "phase pi/Z (r03, AxisForge law)",
              "source": "r03"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_AF"], "series": "phase 0", "source": "AxisForge"} for r in st]
    for name, n in ((f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}", N_LIGHT),
                    (f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f} (Harris Eq. 7.25)", N_HEAVY)):
        recs += _flat(name, "St", "k", ks[::len(ks) - 1], stribeck_constant(n=n))
    c = next(c for c in out["cases"] if c["s_um"] == 0.0)
    c_over_c0 = c["C_iso281_N"] / c["C0_N"]
    spread = max(abs(r["St_AF"] / r["St_phase_half"] - 1.0) for r in st)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F12_s001", variant=f"St_zero_k_{tag}", x="k", log_x=True,
        x_label=r"$k = F_r / C_0$  ($C_0$ Harris Eq. 9.9)", panels={"St": r"$St = Z\,Q_{max} / F_r$, $s = 0$"},
        x_marks={"0.25 C": 0.25 * c_over_c0, "0.5 C": 0.5 * c_over_c0,
                 # A4 at phase 0: k St(k) = 5 (Q_max = Q_lim = C0 / (0.2 Z)), interpolated on the AxisForge points
                 "A4": float(np.exp(np.interp(np.log(5.0), np.log([r["k"] * r["St_AF"] for r in st]), np.log(ks))))},
        colours={CONT: "k", "phase pi/Z (r03, AxisForge law)": "tab:blue", "phase 0": "tab:red",
                 f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}": "0.45",
                 f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f} (Harris Eq. 7.25)": "0.45"},
        caption=f"{fam.name} {lv}: NU210-like, Z = {c['Z']}, s = 0; phase 0 AxisForge, phase pi/Z r03 with the "
                f"AxisForge roller law (1-DOF ring exact at both);\nline the continuous ring of D5; the phase moves St "
                f"by up to {spread:.1%}; 0.25 C, 0.5 C: Harris p. 254 design loads; A4 at k = 5 / St"))
    return figs


def _n1(fam, lv, out, fig_dir):
    """F13 the master surface eps(s_hat_p; F_hat) with the two limit curves; F14 St / 5 and the plane (s_hat_p, k)
    with the rule boundaries; F15 F_hat and St(s = 0) against k."""
    tag, figs, t = f"{fam.name}_{lv}", [], out["tables"]
    ok = [c for c in out["cases"] if "epsilon" in c and np.isfinite(c["epsilon"])]
    pos = [c for c in ok if c["s_hat_p"] > 0.0]
    judge = {k["case_id"]: k for k in out["judge"] if k.get("judged")}
    ks = sorted({c["k"] for c in ok})
    by_k = colours_by(ks, cmap="viridis", fmt=lambda k: f"k = {k:g}")
    xlim = (0.8 * min(c["s_hat_p"] for c in pos), 1.25 * max(c["s_hat_p"] for c in pos))
    surf = t["s001_N1_surface"]
    # F13: surface
    recs = []
    for k in ks:
        recs += [{"s_hat_p": r["s_hat_p"], "quantity": "epsilon", "y": r["epsilon"], "series": f"k = {k:g}",
                  "source": "D5 surface"} for r in surf if r["k"] == k and xlim[0] <= r["s_hat_p"] <= xlim[1]]
    light, heavy = (next(r["F_hat"] for r in surf if r["k"] == k) for k in (ks[0], ks[-1]))
    xs = np.geomspace(*xlim, 40)
    lim_light = f"n = 29/18 limit at k = {ks[0]:g}"
    lim_heavy = f"n = 10/9 limit at k = {ks[-1]:g}"
    recs += [{"s_hat_p": float(x), "quantity": "epsilon", "series": lim_light, "source": "D2",
              "y": eps_master(float(x) * (light / K_LIGHT_ROLLER) ** (-18 / 29), n=29 / 18)} for x in xs]
    recs += [{"s_hat_p": float(x), "quantity": "epsilon", "series": lim_heavy, "source": "D2",
              "y": eps_master(float(x) * heavy ** (-0.9), n=10 / 9)} for x in xs]
    for c in sorted(pos, key=lambda c: c["k"]):
        recs += [{"s_hat_p": c["s_hat_p"], "quantity": "epsilon", "y": c["epsilon"], "series": f"k = {c['k']:g}",
                  "source": "AxisForge"},
                 {"s_hat_p": c["s_hat_p"], "quantity": "resid", "series": f"k = {c['k']:g}", "source": "AxisForge",
                  "y": c["epsilon"] - judge[c["case_id"]]["epsilon_cont"]}]
    fh = [c["F_hat"] for c in ok]
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F13_s001", variant=f"surface_{tag}", log_x=True, x_lim=xlim, x="s_hat_p",
        x_label=r"$\hat s_p = s / (2\,\delta_p)$", y_lim={"epsilon": (0.0, 0.62)}, limits={"epsilon": 0.5, "resid": 0.0},
        panels={"epsilon": r"$\varepsilon$", "resid": r"$\varepsilon - E(\hat s_p; \hat F)$"},
        colours={**by_k, lim_light: "0.35", lim_heavy: "0.35"}, markersize=2.0,
        caption=f"{fam.name} {lv}: {len(pos)} runs with s > 0 (phase 0), colour by load class k (F_hat "
                f"{min(fh):.3g}-{max(fh):.3g}); lines the continuous surface E(s_hat_p; F_hat) of D5 at the median "
                "F_hat of each class;\ngrey the two limit curves of D5 (D2 master curves) at the lightest and heaviest "
                "class: bounds, not judges; lower: the finite Z"))
    # F14: St / 5 and the plane (s_hat_p, k)
    bnd = t["s001_N1_boundaries"]
    c_over_c0 = [c["C_iso281_N"] / c["C0_N"] for c in ok]

    def combo(c):
        return f"fires {c['rules_failed'].replace(';', '+')}" if c["rules_failed"] else "no rule fires"
    ordered = sorted(pos, key=lambda c: (c["rules_failed"].count(";"), c["rules_failed"]))
    tab = matplotlib.colormaps["tab10"]
    cols = {"A1 boundary St = 5": "k", "A4 boundary Q_max = Q_lim": "0.4",
            **{n: tab(i % 10) for i, n in enumerate(dict.fromkeys(combo(c) for c in ordered))}}
    recs = [{"s_hat_p": b["s_hat_p_A1"], "quantity": "k", "y": b["k"], "series": "A1 boundary St = 5",
             "source": "D5 surface"} for b in bnd]
    recs += [{"s_hat_p": b["s_hat_p_A1"], "quantity": "k", "y": b["k_A4"], "series": "A4 boundary Q_max = Q_lim",
              "source": "D5 surface"} for b in bnd]
    for c in ordered:
        recs += [{"s_hat_p": c["s_hat_p"], "quantity": "St5", "y": c["St_over_5"], "series": combo(c),
                  "source": "AxisForge"},
                 {"s_hat_p": c["s_hat_p"], "quantity": "k", "y": c["k"], "series": combo(c), "source": "AxisForge"}]
    top = 1.1 * max(c["St_over_5"] for c in pos)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F14_s001", variant=f"limits_{tag}", log_x=True, x_lim=xlim, x="s_hat_p",
        x_label=r"$\hat s_p = s / (2\,\delta_p)$", log_y=("k",), limits={"St5": 1.0}, markersize=2.0,
        y_lim={"St5": (0.8, top)}, colours=cols,
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, top)},
                 "k": {f"A2: k < 0.02 C/C0 ({min(c_over_c0):.2f}-{max(c_over_c0):.2f})":
                       (0.02 * min(c_over_c0), 0.02 * max(c_over_c0))}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$", "k": r"$k = F_r / C_0$"},
        caption=f"{fam.name} {lv}: {len(pos)} runs (s > 0, phase 0) by all fired rules. Lines on the continuous "
                "surface of D5 (median geometry factor F_hat / k):\nA1 St = 5, A4 Q_max = Q_lim (Eq. 9.9); A2 band "
                "over C/C0; A3 (N_zone) is recorded, not a rule for rollers"))
    # F15: F_hat and St(s = 0) against k
    zero = [c for c in ok if c["s_um"] == 0.0]
    fpk = [g["F_hat_per_k"] for g in t["s001_N1_geometries"]]
    kk = np.geomspace(min(ks), max(ks), 25)
    recs = [{"k": c["k"], "quantity": "F", "y": c["F_hat"], "series": c["envelope"], "source": "AxisForge"}
            for c in zero]
    lo_name = f"D5: F_hat = 3.92 k (1 - gamma)(L/D)^(1/9), factor {min(fpk):.2f}"
    hi_name = f"D5, factor {max(fpk):.2f}"
    for name, f in ((lo_name, min(fpk)), (hi_name, max(fpk))):
        recs += [{"k": float(x), "quantity": "F", "y": f * float(x), "series": name, "source": "D5"} for x in kk]
    f_med = float(np.median(fpk))
    ring_name = f"continuous ring, factor {f_med:.2f}"
    recs += [{"k": float(x), "quantity": "St", "series": ring_name, "source": "D5",
              "y": ring_roller(0.0, f_med * float(x))["St"]} for x in kk]
    recs += [{"k": c["k"], "quantity": "St", "y": c["stribeck"], "series": c["envelope"], "source": "AxisForge"}
             for c in zero]
    n_l = f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}"
    n_h = f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f}"
    for name, n in ((n_l, N_LIGHT), (n_h, N_HEAVY)):
        recs += _flat(name, "St", "k", kk[[0, -1]], stribeck_constant(n=n))
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F15_s001", variant=f"F_hat_k_{tag}", log_x=True, x="k", log_y=("F",),
        x_label=r"$k = F_r / C_0$  ($C_0$ Harris Eq. 9.9)", markersize=2.5,
        panels={"F": r"$\hat F = F_r / (Z c_L \delta_p^{10/9})$", "St": r"$St = Z Q_{max} / F_r$, $s = 0$"},
        colours={ring_name: "k", lo_name: "k", hi_name: "0.4", n_l: "0.45", n_h: "0.45"},
        caption=f"{fam.name} {lv}: s = 0, {len(zero)} runs on {len(fpk)} geometries (phase 0), by envelope; upper: "
                "D5 Eq. F_hat(k) at the extreme geometry factors;\nlower: the continuous ring at the median factor; "
                "the phase pi/Z lowers St by 3-4 % (N0, F12)"))
    return figs


def _n2(fam, lv, out, fig_dir):
    """F16 St over the phase against s_hat_p, one panel per F_hat (2-DOF ring, law Phi); F17 the band
    J_r,disc / J_r,cont - 1 against N_zone per F_hat, the ball band and the AxisForge N1 points; F18 St / 5 of the N2c
    AxisForge cases."""
    tag, figs, t = f"{fam.name}_{lv}", [], out["tables"]
    sweep, bnd, comp, af = t["s001_N2_phase"], t["s001_N2_band"], t["s001_N2_band_vs_ball"], t["s001_N2_axisforge"]
    fhs = sorted({r["F_hat"] for r in sweep})
    zs = sorted({r["Z"] for r in sweep})
    zdraw = [z for z in zs if z in (9, 12, 15, 19)] or zs[:: max(1, len(zs) // 4)]
    cont = "continuous ring (D5)"
    cols = {cont: "k", **colours_by(zdraw, fmt=lambda z: f"Z = {z}")}
    recs = []
    for F in fhs:
        q = f"F{F:g}"
        rows = [r for r in sweep if r["F_hat"] == F and r["s_hat_p"] > 0.0]
        for sh in sorted({r["s_hat_p"] for r in rows}):
            one = [r for r in rows if r["s_hat_p"] == sh]
            recs.append({"s_hat_p": sh, "quantity": q, "y": one[0]["St_cont"], "series": cont, "source": "r03"})
            for Z in zdraw:
                zz = [r for r in one if r["Z"] == Z]
                for src, f in (("max over phase", max), ("min over phase", min)):
                    recs.append({"s_hat_p": sh, "quantity": q, "y": f(r["St_2dof"] for r in zz),
                                 "series": f"Z = {Z}", "source": src})
    xs = [r["s_hat_p"] for r in sweep if r["s_hat_p"] > 0.0]
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F16_s001", variant=f"phase_{tag}", x="s_hat_p", log_x=True, colours=cols,
        x_label=r"$\hat s_p = s / (2\,\delta_p)$", x_lim=(min(xs), max(xs)),
        panels={f"F{F:g}": rf"$St$, $\hat F$ = {F:g}" for F in fhs},
        caption=f"N2a, r03 with the roller law Phi of D5 (2-DOF ring): roller set rotated by psi_0 in [0, pi/Z] "
                f"({len({r['phase_frac'] for r in sweep})} phases); dashed max, dotted min over the phase;\n"
                f"Z {', '.join(map(str, zdraw))} drawn of {zs[0]}-{zs[-1]}; line the continuous ring"))
    by_f = {f"F_hat = {F:g}": c for F, c in zip(fhs, ("tab:blue", "tab:green", "tab:red"))}
    cols = {"AxisForge N1 (phase 0)": "0.6", "balls (deep groove N2b), |dev| max": "k", **by_f}
    recs = [{"N_zone": a["N_zone"], "quantity": "dev", "y": 100.0 * a["dev_AF"], "series": "AxisForge N1 (phase 0)",
             "source": "AxisForge"} for a in af]
    for F in fhs:
        for r in (r for r in bnd if r["F_hat"] == F and r["s_hat_p"] > 0.0):
            for src, key in (("max over phase", "dev_max"), ("min over phase", "dev_min")):
                recs.append({"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r[key], "series": f"F_hat = {F:g}",
                             "source": src})
    for r in comp:
        for sign in (1.0, -1.0):
            recs.append({"N_zone": 0.5 * (r["N_zone_from"] + r["N_zone_to"]), "quantity": "dev",
                         "y": sign * 100.0 * r["ball_dev_abs_max"], "series": "balls (deep groove N2b), |dev| max",
                         "source": "+" if sign > 0 else "-"})
    lim5 = next(r for r in t["s001_N2_limits"] if r["F_hat"] == "all")
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F17_s001", variant=f"band_{tag}", x="N_zone", x_label=r"$N_{zone} = Z \psi_l / \pi$",
        colours=cols, markersize=1.5, y_lim={"dev": (-30.0, 30.0)}, limits={"dev": 0.0},
        filled_sources=("max over phase", "min over phase"),
        x_marks={f"{tol:.0%}: {lim5[f'N_zone_{tol:g}']:.2f}": lim5[f"N_zone_{tol:g}"] for tol in (0.02, 0.05, 0.10)
                 if np.isfinite(lim5[f"N_zone_{tol:g}"])},
        panels={"dev": r"$J_{r,disc} / J_{r,cont} - 1$ [%]"},
        caption=f"N2b, r03 1-DOF ring, law Phi: max and min over the phase for each (Z {zs[0]}-{zs[-1]}, s_hat_p), "
                f"by F_hat; black: the ball band (|dev| max per N_zone bin);\ngrey: {len(af)} AxisForge N1 runs "
                "(phase 0) against the continuous ring; vertical: N_zone above which every phase, Z and F_hat stays "
                "within the tolerance"))
    cases = [c for c in out["cases"] if c.get("s_hat_p", 0.0) > 0.0 and "St_over_5" in c]
    envs = list(dict.fromkeys(c["envelope"] for c in cases))
    recs = [{"s_hat_p": c["s_hat_p"], "quantity": "St5", "y": c["St_over_5"], "series": c["envelope"],
             "source": "AxisForge"} for c in cases]
    xs = np.geomspace(0.8 * min(c["s_hat_p"] for c in cases), 1.25 * max(c["s_hat_p"] for c in cases), 25)
    lines = {}
    for p in sorted({c["P_over_C"] for c in cases})[:: 3]:
        F = float(np.median([c["F_hat"] for c in cases if c["P_over_C"] == p]))
        name = f"continuous ring, P/C = {p:g} (F_hat {F:.2f})"
        lines[name] = "k" if not lines else "0.45"
        recs += [{"s_hat_p": float(x), "quantity": "St5", "y": ring_roller(float(x), F)["St"] / 5.0, "series": name,
                  "source": "D5"} for x in xs]
    top = 1.05 * max(r["y"] for r in recs)
    figs.append(plots.load_zone_sweep(
        recs, fig_dir, "F18_s001", variant=f"st5_{tag}", x="s_hat_p", x_label=r"$\hat s_p = s / (2\,\delta_p)$",
        log_x=True, limits={"St5": 1.0}, colours=lines, x_lim=(xs[0], xs[-1]), y_lim={"St5": (0.75, top)},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, top)}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$"},
        caption=f"N2c: {len(cases)} AxisForge runs (phase 0), {len(envs)} envelopes (ASSUMED Z, D_we), clearance "
                "groups C2-C5 at both limits,\nP/C 0.02-0.2; lines the continuous ring of D5 at the lightest and "
                "heaviest P/C"))
    return figs
