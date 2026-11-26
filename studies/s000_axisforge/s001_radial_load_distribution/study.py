"""Run of s001 by family and level (``inputs.FAMILIES``); each run is one point (eps, J_r) of Harris Eq. 7.22.

Each run solves ONE bearing alone (AxisForge ISO/TS 16281 ``solve_contact``: no shaft, no FEM node), under a
pure radial load on the local ``phi = 0``. r03 judges every ball run at the SAME azimuths, stiffness,
clearance and load (Harris Eqs 7.16-7.17), and gives the continuous curve ``J_r(eps)`` (Eq. 7.20).
Roller runs are recorded, not judged (ISO reference profile, see ``inputs.cylindrical_roller``).

Steps: :func:`run` (solve, records, judge -> ``results/<family>/<level>/s001_*.csv``), :func:`criteria`
(README section 6), :func:`figures` (README section 7, drawn by ``studies/outputs``; nothing is drawn here).
Units: AxisForge mm, N, rad; r03 SI (m, N); degrees only in the records (``*_deg``).
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
from axisforge.outputs._format import write_records_csv
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import (
    ISO16281BallSolver, ISO16281RollerSolver)
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.validation import check_bearing_ready
from scipy.optimize import brentq

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.r00_analytical_references.r03_load_zone import (ring_load_distribution, sjovall_integrals,
                                                              solve_ring_displacement, stribeck_constant)

from .inputs import FAMILIES, Family
from .inputs.common import E_PRIME

RESULTS = Path(__file__).resolve().parent / "results"

# README section 6 (proposals until the first run)
BALANCE_RTOL = 1e-6   # |residual| <= 1e-6 F_r (ISO Eq. (16)); AxisForge's ``ok`` is recorded, not trusted (R-1021)
TOL_C0 = 1e-9         # ball azimuths [rad]: first on the load line, spacing 2 pi / Z
TOL_C1 = 1e-4         # max |Q_j(AxisForge) - Q_j(r03 discrete)| / Q_max
TOL_C3 = 1e-4         # |J_r(AxisForge) / J_r(r03 discrete at the run's eps) - 1|
TOL_C5 = 1e-6         # |delta_a + A sin(alpha_0)| [mm]: ring axially centred under F_a = 0 (derivation D1, step 1)

_SOLVER = {"ball": ISO16281BallSolver, "roller": ISO16281RollerSolver}


# ------------------------------------------------------------------------------------------- one run
def solve_bearing(kind: str, bearing, Fr_N: float, *, tol: float | None = None):
    """ISO/TS 16281 load distribution of ONE bearing alone, pure radial load, untilted rings.

    ``kind`` "ball": ``ISO16281BallSolver.solve_contact`` (Eqs (12)-(17)); "roller":
    ``ISO16281RollerSolver.solve_contact`` (Eqs (38)-(45), laminae). Initial guesses 0 -> AxisForge's own.
    The readiness check that ``solve()`` runs first is run here too.
    """
    cls = _SOLVER[kind]
    check_bearing_ready(bearing, bearing.label, cls.CAPABILITY)
    solver = cls() if tol is None else cls(tol=tol)
    if kind == "ball":
        return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, Fa=0.0, delta_r_init=0.0, delta_a_init=0.0,
                                    psi=0.0, phi_Fr=0.0)
    return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, delta_r_init=0.0, psi=0.0, phi_Fr=0.0)


def records(family: Family, bearing, result, Fr_N: float, tags: dict | None = None) -> tuple[dict, list[dict]]:
    """One case record and one record per rolling element; ``tags`` (the domain of the case, ``inputs``) lead both.

    Case: the tags, then ``family``, ``s_um``, ``Fr_N``, ``Z``, ``delta_r_um``, ``delta_a_um`` (ball), ``Q_max_N``,
    ``n_loaded``, ``epsilon`` (Harris Eq. 7.12, ``1/2 (1 - s / (2 delta_r))``), ``psi_l_deg`` (Eq. 7.13), ``J_r``
    (``F_r / (Z Q_max)``, Eq. 7.19), ``stribeck`` (``Z Q_max / F_r``), ``residual_N``, ``balanced``, ``ok``,
    ``n_eval`` (AxisForge's ``n_iter``: residual evaluations, not iterations). The groups of derivation D2, balls
    only (NaN for rollers): ``delta_star_mm = (F_r / (Z cp))^(1/n)`` (the approach that would carry ``F_r`` with
    ``J_r = 1``, Eq. 7.22), ``s_hat = (s/2) / delta_star`` and ``cp_tilde = cp / (E' D_w^0.5)`` (``cp`` ISO
    Eq. (13) [N/mm^1.5], ``E'`` of ``inputs.common`` [MPa], ``D_w`` [mm]: dimensionless).
    Elements: the tags, then ``family``, ``s_um``, ``Fr_N``, ``j``, ``phi_deg`` (local, 0 on the load line), ``Q_N``,
    ``alpha_deg``.
    """
    tags = tags or {}
    row = result.row      # single-row result; roller Q_j = sum of the lamina loads q_jk (solve_contact)
    Q = np.asarray(row.Q_j, dtype=float)
    s, dr, Z = float(bearing.s), float(result.delta_r), int(bearing.Z)
    eps = 0.5 * (1.0 - s / (2.0 * dr)) if dr > 0.0 else math.nan
    case = {**tags, "family": family.name, "s_um": round(1e3 * s, 3), "Fr_N": Fr_N, "Z": Z,
            "delta_r_um": 1e3 * dr, "delta_a_um": 1e3 * float(result.delta_a),
            "Q_max_N": float(Q.max()), "n_loaded": int((Q > 0.0).sum()), "epsilon": eps,
            "psi_l_deg": math.degrees(math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * eps)))) if dr > 0.0 else math.nan,
            "J_r": Fr_N / (Z * float(Q.max())), "stribeck": Z * float(Q.max()) / Fr_N,
            "residual_N": float(result.residual), "balanced": bool(float(result.residual) <= BALANCE_RTOL * Fr_N),
            "ok": bool(result.ok), "n_eval": int(result.n_iter),
            "delta_star_mm": math.nan, "s_hat": math.nan, "cp_tilde": math.nan}
    if family.kind == "ball":
        cp = float(bearing.cp)
        delta_star = (Fr_N / (Z * cp)) ** (1.0 / family.n)
        case.update(delta_star_mm=delta_star, s_hat=0.5 * s / delta_star,
                    cp_tilde=cp / (E_PRIME * math.sqrt(float(bearing.Dw))),
                    C5_delta_a_err_mm=abs(float(result.delta_a) + bearing.A * math.sin(bearing.alpha_0)))
    elements = [{**tags, "family": family.name, "s_um": case["s_um"], "Fr_N": Fr_N, "j": j,
                 "phi_deg": math.degrees(p), "Q_N": float(q), "alpha_deg": math.degrees(float(a))}
                for j, (p, q, a) in enumerate(zip(row.phi_j, Q, row.alpha_j))]   # roller: alpha_j = alpha_0
    return case, elements


# ------------------------------------------------------------------------------------------- judge (r03)
def _k_n_si(bearing) -> float:
    """ISO ``cp`` [N/mm^1.5] as r03's ``K_n`` [N/m^1.5]: ``Q = cp delta_mm^1.5 = cp (1e3 delta_m)^1.5``."""
    return float(bearing.cp) * 1e3 ** 1.5


def j_r_discrete(eps: float, psi_rad, *, n: float = 1.5) -> float:
    """``J_r`` of the discrete sum (Harris Eq. 7.17) at ``eps`` for the azimuths ``psi_rad``; load-free.

    r03's ring at ``delta_r = 1`` with the clearance that gives ``eps`` (Eq. 7.12: ``P_d = 2 delta_r (1 - 2 eps)``);
    ``J_r = F_r / (Z Q_max)`` depends neither on ``K_n`` nor on the scale.
    """
    ring = ring_load_distribution(1.0, psi_rad=psi_rad, K_n=1.0, n=n, clearance_m=2.0 * (1.0 - 2.0 * eps))
    return ring["Fr_N"] / (len(psi_rad) * ring["Q_max_N"])


def s_hat_master(eps: float, *, n: float = 1.5) -> float:
    """``s_hat`` on the continuous master curve at ``eps`` (derivation D2): ``s_hat^-n = (2 eps/(1 - 2 eps))^n J_r``.

    Eq. 7.22 divided by ``Z K_n delta_star^n = F_r``, with Eq. 7.12 (``delta_r - s/2 = (s/2) 2 eps / (1 - 2 eps)``);
    ``J_r`` of Eq. 7.20 (r03). ``eps = 0.5`` (zero clearance) gives 0.
    """
    if eps >= 0.5:
        return 0.0
    return ((2.0 * eps / (1.0 - 2.0 * eps)) ** n * sjovall_integrals(eps, n=n)["J_r"]) ** (-1.0 / n)


def eps_master(s_hat: float, *, n: float = 1.5) -> float:
    """``eps`` on the continuous master curve at ``s_hat``: the inverse of :func:`s_hat_master`.

    New because r03 gives ``J_r(eps)`` and not this inverse. Root of ``s_hat (2 eps/(1 - 2 eps)) J_r^(1/n) = 1``,
    increasing in ``eps`` and finite over the bracket; ``s_hat = 0`` gives 0.5.
    """
    if s_hat <= 0.0:
        return 0.5

    def f(e):
        return s_hat * 2.0 * e / (1.0 - 2.0 * e) * sjovall_integrals(e, n=n)["J_r"] ** (1.0 / n) - 1.0
    return brentq(f, 1e-9, 0.5 - 1e-12, xtol=1e-14)


def judge(family: Family, bearing, case: dict, elements: list[dict]) -> dict:
    """r03 against one case: C0, C1 (balls), C3, R1, R2 (balls) fields. Rollers: C3 and R1 recorded only."""
    out = {"family": case["family"], "level": case.get("level", ""), "s_um": case["s_um"], "Fr_N": case["Fr_N"],
           "kind": family.kind}
    if not elements or not math.isfinite(case["epsilon"]):
        return {**out, "judged": False}
    phi = np.radians([e["phi_deg"] for e in elements])
    Q = np.array([e["Q_N"] for e in elements])
    Z, eps, n = len(phi), case["epsilon"], family.n
    order = np.sort(np.mod(phi, 2.0 * np.pi))
    spacing = np.diff(np.r_[order, order[0] + 2.0 * np.pi])
    J_disc = j_r_discrete(eps, phi, n=n)
    out.update(judged=True, Z=Z, C0_phi0_rad=float(order[0]),
               C0_spacing_err_rad=float(np.max(np.abs(spacing - 2.0 * np.pi / Z))),
               epsilon=eps, J_r_AF=case["J_r"], J_r_r03_discrete=J_disc,
               J_r_r03_continuous=sjovall_integrals(eps, n=n)["J_r"],
               J_r_r03_continuous_n1p1=sjovall_integrals(eps, n=1.1)["J_r"] if family.kind == "roller" else math.nan,
               C3_rel=abs(case["J_r"] / J_disc - 1.0),
               R1_rel_to_continuous=case["J_r"] / sjovall_integrals(eps, n=n)["J_r"] - 1.0)
    if family.kind == "ball":
        ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=_k_n_si(bearing), n=n,
                                       clearance_m=1e-6 * case["s_um"])
        e_cont = eps_master(case["s_hat"], n=n)
        out.update(r03_delta_r_um=1e6 * ring["delta_r_m"],
                   C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                   s_hat=case["s_hat"], epsilon_master=e_cont, R2_eps_minus_master=eps - e_cont)
    return out


def criteria(family: Family, level: str, cases: list[dict], judged: list[dict]) -> list[dict]:
    """S0, C0-C5, R1, R2 of README section 6 for the runs of one family and level.

    Rows: ``family``, ``level``, ``id``, ``what``, ``verdict`` (PASS / FAIL / RECORD), ``detail``.
    """
    rows = []
    js = [k for k in judged if k["judged"]]
    ball = family.kind == "ball"

    def add(cid, what, ok, detail):
        verdict = "PASS" if ok is True else "FAIL" if ok is False else "RECORD"
        rows.append({"family": family.name, "level": level, "id": cid, "what": what, "verdict": verdict,
                     "detail": detail})

    solved = [c for c in cases if "residual_N" in c]
    add("S0", "every case solved", len(solved) == len(cases), f"{len(solved)}/{len(cases)}")
    if not js:
        return rows
    c0 = max(max(abs(k["C0_phi0_rad"]), k["C0_spacing_err_rad"]) for k in js)
    add("C0", "element azimuths: first on the load line, spacing 2 pi / Z", c0 <= TOL_C0, f"max {c0:.2e} rad")
    if ball:
        c1 = max(k["C1_dQ_over_Qmax"] for k in js)
        add("C1", "AxisForge = discrete Harris Eq. 7.17 (r03), ball by ball", c1 <= TOL_C1,
            f"max |dQ|/Q_max = {c1:.2e}")
    nb = sum(c["balanced"] for c in solved)
    add("C2", "radial balance |residual| <= 1e-6 F_r", nb == len(solved),
        f"{nb}/{len(solved)}; AxisForge ok flag {sum(c['ok'] for c in solved)}/{len(solved)}")
    c3 = max(k["C3_rel"] for k in js)
    add("C3", "J_r depends on eps only: every F_r on the discrete curve J_r(eps)", (c3 <= TOL_C3) if ball else None,
        f"max |J_r/J_r,disc - 1| = {c3:.2e}" + ("" if ball else " (roller: ISO profile, recorded)"))
    zero = [c for c in solved if c["s_um"] == 0.0]
    if zero:
        e = max(abs(c["epsilon"] - 0.5) for c in zero)
        st = sorted({round(c["stribeck"], 4) for c in zero})
        add("C4", "s = 0: eps = 0.5; Z Q_max / F_r vs Stribeck (Harris Eq. 7.23 / 7.25)", e <= 1e-9,
            f"max |eps - 0.5| = {e:.1e}; Z Q_max/F_r = {st} vs {stribeck_constant(n=family.n):.4f} "
            "(continuous; the difference is " + ("the finite-Z effect A1, derivation D1)" if ball else
                                                 "the ISO profile and the finite Z, README sec. 6)"))
    if ball:
        c5 = max(c["C5_delta_a_err_mm"] for c in solved)
        add("C5", "ring axially centred under F_a = 0: delta_a = -A sin(alpha_0) (Eq. (12) -> Harris 7.10)",
            c5 <= TOL_C5, f"max |delta_a + A sin(alpha_0)| = {c5:.1e} mm")
    r1 = [k["R1_rel_to_continuous"] for k in js]
    add("R1", "distance to the continuous curve Eq. 7.20 (finite Z; rollers also the ISO profile)", None,
        f"J_r/J_r,cont - 1 from {min(r1):+.2%} to {max(r1):+.2%}")
    if ball:
        r2 = [k["R2_eps_minus_master"] for k in js]
        add("R2", "distance to the continuous master curve eps(s_hat) (derivation D2; finite Z, as R1)", None,
            f"eps - eps_cont(s_hat) from {min(r2):+.4f} to {max(r2):+.4f}")
    return rows


# ------------------------------------------------------------------------------------------- run, figures
def _select(family: str | None, level: str | None):
    """``(Family, level name)`` pairs of ``FAMILIES``, all when ``None``."""
    for f in ([family] if family else FAMILIES):
        for lv in ([level] if level else FAMILIES[f].levels):
            if lv in FAMILIES[f].levels:
                yield FAMILIES[f], lv


def run(family: str | None = None, level: str | None = None, results=RESULTS) -> dict:
    """Solve every case of the selected families and levels, judge it, write the csv of each.

    Output ``results/<family>/<level>/s001_{cases,elements,judge,criteria}.csv``; returns
    ``{(family, level): {"cases", "elements", "judge", "criteria", "seconds"}}``.
    """
    outputs = {}
    for fam, lv in _select(family, level):
        t0 = time.perf_counter()
        cases, elements, judged = [], [], []
        for c in fam.levels[lv].cases():
            bearing, Fr, tags = c["bearing"], c["Fr_N"], c["tags"]
            try:
                result = solve_bearing(fam.kind, bearing, Fr)
            except Exception as exc:                                  # noqa: BLE001 -- recorded, not hidden
                cases.append({**tags, "family": fam.name, "s_um": round(1e3 * float(bearing.s), 3), "Fr_N": Fr,
                              "error": f"{type(exc).__name__}: {exc}"})
                judged.append({"family": fam.name, "level": lv, "s_um": cases[-1]["s_um"], "Fr_N": Fr,
                               "judged": False})
                continue
            case, rows = records(fam, bearing, result, Fr, tags)
            cases.append(case)
            elements += rows
            judged.append(judge(fam, bearing, case, rows))
        crit = criteria(fam, lv, cases, judged)
        out_dir = Path(results) / fam.name / lv
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, recs in (("cases", cases), ("elements", elements), ("judge", judged), ("criteria", crit)):
            write_records_csv(out_dir / f"s001_{name}.csv", recs)
        outputs[(fam.name, lv)] = {"cases": cases, "elements": elements, "judge": judged, "criteria": crit,
                                   "seconds": time.perf_counter() - t0}
    return outputs


def _figures_n0(fam: Family, lv: str, out: dict, out_dir: Path) -> list[Path]:
    """N0: F3 (J_r against eps by F_r on Eq. 7.20) and, for balls, F0-F2 at the base load."""
    cases, elements, judged = out["cases"], out["elements"], out["judge"]
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in cases if "epsilon" in c]
    recs = [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"],
             "series": f"F_r = {k['Fr_N'] / 1e3:g} kN", "source": "AxisForge"} for k in judged if k["judged"]]
    ns = (fam.n,) if fam.kind == "ball" else (1.5, fam.n, 1.1)   # rollers: point, Eq. 7.9, Table 7.1
    for n in ns:
        for e in np.linspace(0.01, 0.5, 100):
            recs.append({"epsilon": float(e), "quantity": "J_r", "y": sjovall_integrals(float(e), n=n)["J_r"],
                         "series": f"Eq. 7.20, n = {'10/9' if n == 10 / 9 else f'{n:g}'}", "source": "r03"})
    figs.append(plots.load_zone_sweep(recs, out_dir, "s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": sjovall_integrals(0.5, n=fam.n)["J_r"]},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r); "
                                              "Harris Eq. 7.22"))
    if fam.kind != "ball":
        return figs
    base = [c for c in ok if c["Fr_N"] == 5_000.0]
    pick = {c["s_um"]: c for c in base if c["s_um"] in (0.0, 40.0, 120.0)}
    if 40.0 in pick:
        c = pick[40.0]
        figs.append(plots.ring_displacement({"s_um": c["s_um"], "delta_r_um": c["delta_r_um"],
                                             "psi_l_deg": c["psi_l_deg"]}, out_dir, "s001", variant=tag,
                                            caption=f"6210-like, Z = {c['Z']}, F_r = {c['Fr_N']:.0f} N, AxisForge"))
    recs = []
    for s in (0.0, 40.0):
        if s not in pick:
            continue
        c, panel = pick[s], f"s = {s:.0f} um"
        recs += [{"panel": panel, "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
                 for e in elements if e["Fr_N"] == 5_000.0 and e["s_um"] == s]
        for p in np.linspace(-c["psi_l_deg"], c["psi_l_deg"], 61):
            q = c["Q_max_N"] * max(0.0, 1.0 - (1.0 - math.cos(math.radians(p))) / (2.0 * c["epsilon"])) ** 1.5
            recs.append({"panel": panel, "source": "r03 Eq. 7.15", "phi_deg": float(p), "Q_N": q})
        recs.append({"panel": panel, "source": "meta", "epsilon": c["epsilon"], "psi_l_deg": c["psi_l_deg"],
                     "Q_max_N": c["Q_max_N"], "s_um": s})
    if recs:
        figs.append(plots.load_field(recs, out_dir, "s001", variant=tag,
                                     caption="6210-like, Z = 9, F_r = 5 kN; balls AxisForge, field Harris Eq. 7.15"))
    recs = [{"series": f"s = {e['s_um']:.0f} um", "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
            for e in elements if e["Fr_N"] == 5_000.0 and e["s_um"] in pick]
    if recs:
        figs.append(plots.element_loads(recs, out_dir, "s001", polar=True, marks_deg=(0.0,),
                                        variant=f"clearance_{tag}",
                                        caption="6210-like, Z = 9, F_r = 5 kN; phi local, 0 on the load line (R-003)"
                                                "; dash-dot: F_r"))
    return figs


def _figures_n1(fam: Family, lv: str, out: dict, out_dir: Path) -> list[Path]:
    """N1 (balls): (a) eps against s_hat on the master curve, (b) J_r against eps by Z, (c) cp_tilde against gamma."""
    tag = f"{fam.name}_{lv}"
    ok = [c for c in out["cases"] if "epsilon" in c and math.isfinite(c["epsilon"])]
    figs = []
    # (a) the collapse: every geometry, load and clearance on one curve eps(s_hat) (derivation D2)
    recs = [{"s_hat": c["s_hat"], "quantity": "epsilon", "y": c["epsilon"], "series": c["envelope"],
             "source": "AxisForge"} for c in ok]
    s_max = max(c["s_hat"] for c in ok)
    for e in np.linspace(0.005, 0.5, 200):
        sh = s_hat_master(float(e), n=fam.n)
        if sh <= 1.05 * s_max:
            recs.append({"s_hat": sh, "quantity": "epsilon", "y": float(e), "series": "master curve D2",
                         "source": "r03 Eq. 7.20"})
    figs.append(plots.load_zone_sweep(recs, out_dir, "s001", x="s_hat", x_label=r"$\hat s = (s/2)/\delta^*$",
                                      panels={"epsilon": r"$\varepsilon$"}, limits={"epsilon": 0.5},
                                      variant=f"master_{tag}",
                                      caption=f"{fam.name} {lv}: {len(ok)} runs; series by envelope; "
                                              r"line: $\hat s^{-n} = (2\varepsilon/(1-2\varepsilon))^n J_r$"))
    # (b) J_r against eps, by Z: the finite-Z spread (A1) around Eq. 7.20
    recs = [{"epsilon": c["epsilon"], "quantity": "J_r", "y": c["J_r"], "series": f"Z = {c['Z']}",
             "source": "AxisForge"} for c in sorted(ok, key=lambda c: c["Z"])]
    for e in np.linspace(0.01, 0.5, 100):
        recs.append({"epsilon": float(e), "quantity": "J_r", "y": sjovall_integrals(float(e), n=fam.n)["J_r"],
                     "series": f"Eq. 7.20, n = {fam.n:g}", "source": "r03"})
    figs.append(plots.load_zone_sweep(recs, out_dir, "s001", x="epsilon", x_label=r"$\varepsilon$",
                                      panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                                      limits={"J_r": sjovall_integrals(0.5, n=fam.n)["J_r"]},
                                      variant=f"jr_curve_{tag}",
                                      caption=f"{fam.name} {lv}: series by ball count Z; line Harris Eq. 7.20"))
    # (c) the stiffness group against the conformity group (one point per geometry)
    geoms = {(c["envelope"], c["Dw_mm"], c["Z"]): c for c in ok}
    recs = [{"gamma": c["gamma"], "quantity": "cp_tilde", "y": c["cp_tilde"], "series": c["envelope"],
             "source": "AxisForge"} for c in geoms.values()]
    figs.append(plots.load_zone_sweep(recs, out_dir, "s001", x="gamma", x_label=r"$\gamma = D_w / D_{pw}$",
                                      panels={"cp_tilde": r"$\tilde c_p = c_p / (E' D_w^{1/2})$"},
                                      variant=f"cp_gamma_{tag}",
                                      caption=f"{fam.name} {lv}: one point per geometry; series by envelope; "
                                              "f = 0.52 fixed"))
    return figs


def figures(outputs: dict, results=RESULTS) -> list[Path]:
    """README section 7, per family and level (records in, PNG out through studies/outputs, next to the csv)."""
    figs = []
    for (f, lv), out in outputs.items():
        fam, out_dir = FAMILIES[f], Path(results) / f / lv
        if lv == "N0":
            figs += _figures_n0(fam, lv, out, out_dir)
        elif lv == "N1" and fam.kind == "ball":
            figs += _figures_n1(fam, lv, out, out_dir)
    return figs


if __name__ == "__main__":
    from axisforge.outputs._format import format_table
    parser = argparse.ArgumentParser(description="s001 by family and level")
    parser.add_argument("--family", choices=sorted(FAMILIES))
    parser.add_argument("--level")
    args = parser.parse_args()
    output = run(args.family, args.level)
    for (f, lv), out in output.items():
        n_err = sum("error" in c for c in out["cases"])
        print(f"{f} {lv}: {len(out['cases'])} cases, {n_err} failed, {out['seconds']:.1f} s")
    print(format_table((("family", "family", "s"), ("level", "level", "s"), ("id", "id", "s"),
                        ("verdict", "verdict", "s"), ("detail", "detail", "s")),
                       [r for out in output.values() for r in out["criteria"]]))
    for path in figures(output):
        print(path)
