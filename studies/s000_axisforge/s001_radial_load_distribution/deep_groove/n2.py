"""N2 of the deep groove family: where Eq. 7.22's continuous integral and the rating approximation stop holding.

AxisForge always puts a ball on the load line (phase 0, review F1.1), so the phase of the ball set is varied with
r03 (``ring_load_distribution`` / ``solve_ring_displacement`` take any azimuths). r03 is dimensionless here:
``K_n = 1``, ``delta* = 1`` so ``F_r = Z``, and the clearance ``s = 2 s_hat`` (derivation D2). Balls, ``n = 3/2``.

- N2a (:func:`phase_sweep`): ``psi_0`` in ``[0, pi/Z]`` for ``Z`` 6-12 on the ``s_hat`` grid; ``St = Z Q_max / F_r``
  with the largest ACTUAL ball load and Harris's ``Q_line`` (the load on the load line). Two ring models:
  r03's one-degree-of-freedom ring (displacement along the load line, H6 of D1) and a two-degree-of-freedom ring
  (:func:`solve_2dof`: the displacement vector that balances ``F_r`` with zero transverse force).
- N2b (:func:`band`): at fixed ``eps`` the deviation ``J_r,disc / J_r,cont - 1`` of the 1-DOF ring over the phase
  (``J_r,disc = F_r / (Z Q_max)``, actual ``Q_max``; ``J_r,cont`` Eq. 7.20), against ``N_zone = Z psi_l / pi``;
  :func:`n_zone_limits` gives the ``N_zone`` above which every phase stays within 2, 5, 10 %; :func:`axisforge_in_band`
  checks every AxisForge N1 point (phase 0) against the band.
- N2c: the AxisForge cases of the level (``levels.cases_n2``) and :func:`st5_table`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from axisforge.outputs._format import read_records_csv
from scipy.optimize import minimize, root

from studies.r00_analytical_references.r03_load_zone import (ring_load_distribution, sjovall_integrals,
                                                              solve_ring_displacement)

from ..evaluation import Rules
from .inputs import INPUTS

N2_PHASES, N2_PSI_L_DEG, N2_S_HAT = INPUTS.n2_phases, INPUTS.n2_psi_l_deg, INPUTS.n2_s_hat
N2_TOLERANCES, N2_Z, N2_Z_BAND = INPUTS.n2_tolerances, INPUTS.n2_Z, INPUTS.n2_Z_band

TOL_BAND = 1e-6        # criterion B1: AxisForge N1 point inside the r03 band over the phase


def azimuths(Z: int, frac: float) -> np.ndarray:
    """Ball azimuths from the load line, the set rotated by ``psi_0 = frac pi / Z``."""
    return frac * math.pi / Z + 2.0 * math.pi * np.arange(Z) / Z


def _forces(Q, psi) -> tuple[float, float]:
    """Force of the balls on the ring along the load line and across it (Harris Eq. 7.16 and its transverse part)."""
    return float(np.sum(Q * np.cos(psi))), float(np.sum(Q * np.sin(psi)))


def solve_2dof(Fr: float, psi, *, n: float, clearance: float, guess: float, law=None, energy=None) -> dict:
    """Two-degree-of-freedom ring: the displacement ``(d_x, d_y)`` whose ball loads give ``(F_r, 0)``.

    Ball compression ``delta_j = d_x cos psi_j + d_y sin psi_j - s/2`` (D1 Eq. 7.10 with the displacement turned
    by ``theta``): r03 ``ring_load_distribution`` at ``delta_r = |d|`` and azimuths ``psi_j - theta``. The balance
    is the stationary point of the potential ``Pi = sum K_n/(n+1) max(delta_j, 0)^(n+1) - F_r d_x`` (gradient:
    the ball forces minus the load), convex in ``(d_x, d_y)``: minimised with BFGS from the 1-DOF solution
    ``(guess, 0)``, then polished with ``scipy.optimize.root`` (hybr) on the force balance.

    ``law``, ``energy``: an element law that is not a power (r03 ``law=``, e.g. the profiled roller of D5) and its
    elastic energy ``energy(delta) = int_0^delta law`` (array in, array out), which replaces ``K_n delta^(n+1)/(n+1)``
    in the potential (still convex: the law is increasing). Without ``energy`` the force balance is solved with
    ``root`` from the 1-DOF solution directly (``converged`` reports it).
    """
    psi = np.asarray(psi)

    def state(x):
        d, th = math.hypot(*x), math.atan2(x[1], x[0])
        return ring_load_distribution(d, psi_rad=psi - th, K_n=1.0, n=n, clearance_m=clearance, law=law), d

    def grad(x):                                    # x in units of guess; gradient of Pi / (F_r guess)
        fx, fy = _forces(state(guess * np.asarray(x))[0]["Q_N"], psi)
        return np.array([fx / Fr - 1.0, fy / Fr])

    def pot(x):
        ring = state(guess * np.asarray(x))[0]
        d = np.clip(ring["delta_psi_m"], 0.0, None)
        e = float(np.sum(energy(d))) if law is not None else float(np.sum(d ** (n + 1.0))) / (n + 1.0)
        return e / (Fr * guess) - x[0], grad(x)
    x = np.array([1.0, 0.0])
    if law is None or energy is not None:
        x = minimize(pot, x, jac=True, method="BFGS", options={"gtol": 1e-12, "maxiter": 500}).x
    sol = root(grad, x, method="hybr", tol=1e-15)
    x = sol.x if np.max(np.abs(grad(sol.x))) <= np.max(np.abs(grad(x))) else x
    ring, d = state(guess * x)
    res = float(np.max(np.abs(grad(x))))
    return {"Q_N": ring["Q_N"], "d": d, "theta_deg": math.degrees(math.atan2(x[1], x[0])),
            "eps": 0.5 * (1.0 - clearance / (2.0 * d)), "residual": res, "converged": res <= 1e-9}


def _j_cont(eps: float, n: float) -> float:
    return sjovall_integrals(min(max(eps, 0.0), 0.5), n=n)["J_r"]


def phase_sweep(n: float = 1.5) -> list[dict]:
    """N2a records, one per ``(Z, s_hat, psi_0)``: 1-DOF (r03 ``solve_ring_displacement``) and 2-DOF rings.

    Fields: ``Z``, ``s_hat``, ``phase_frac`` (``psi_0 Z / pi``), ``psi0_deg``; 1-DOF: ``eps``, ``N_zone``,
    ``St`` (actual ``Q_max``), ``St_line`` (``Q_line``, Harris), ``transverse_over_Fr`` (the force across the load
    line the 1-DOF ring leaves unbalanced), ``dev`` (``J_r / J_r,cont(eps) - 1``); 2-DOF: ``St_2dof``,
    ``eps_2dof``, ``N_zone_2dof``, ``dev_2dof``, ``theta_2dof_deg`` (displacement direction), ``residual_2dof``,
    ``converged_2dof``; ``St_cont`` = ``1 / J_r,cont`` at the 1-DOF ``eps``.
    """
    out = []
    for Z in N2_Z:
        for s_hat in N2_S_HAT:
            for i in range(N2_PHASES):
                frac = i / (N2_PHASES - 1)
                psi, Fr, c = azimuths(Z, frac), float(Z), 2.0 * s_hat
                one = solve_ring_displacement(Fr, psi_rad=psi, K_n=1.0, n=n, clearance_m=c)
                two = solve_2dof(Fr, psi, n=n, clearance=c, guess=one["delta_r_m"])
                eps, eps2 = one["epsilon"], two["eps"]
                st, st2 = Z * float(one["Q_N"].max()) / Fr, Z * float(two["Q_N"].max()) / Fr
                out.append({"Z": Z, "s_hat": s_hat, "phase_frac": frac, "psi0_deg": math.degrees(frac * math.pi / Z),
                            "eps": eps, "N_zone": Z * math.acos(1.0 - 2.0 * eps) / math.pi,
                            "St": st, "St_line": Z * one["Q_max_N"] / Fr, "St_cont": 1.0 / _j_cont(eps, n),
                            "transverse_over_Fr": _forces(one["Q_N"], psi)[1] / Fr,
                            "dev": (1.0 / st) / _j_cont(eps, n) - 1.0,
                            "St_2dof": st2, "eps_2dof": eps2,
                            "N_zone_2dof": Z * math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * eps2))) / math.pi,
                            "dev_2dof": (1.0 / st2) / _j_cont(eps2, n) - 1.0, "theta_2dof_deg": two["theta_deg"],
                            "residual_2dof": two["residual"], "converged_2dof": two["converged"]})
    return out


def phase_of_max(sweep: list[dict]) -> list[dict]:
    """Per ``(Z, s_hat)``: the phase of the largest ``St`` for each ring model, and whether it is phase 0."""
    out = []
    for Z in N2_Z:
        for s_hat in N2_S_HAT:
            rows = [r for r in sweep if r["Z"] == Z and r["s_hat"] == s_hat]
            rec = {"Z": Z, "s_hat": s_hat, "N_zone_phase0": rows[0]["N_zone"]}
            for key, tag in (("St", "1dof"), ("St_2dof", "2dof")):
                top = max(rows, key=lambda r: r[key])
                rec.update({f"max_phase_frac_{tag}": top["phase_frac"],
                            f"max_at_phase0_{tag}": rows[0][key] >= top[key] * (1.0 - 1e-12),
                            f"St_spread_{tag}": top[key] / min(r[key] for r in rows) - 1.0})
            out.append(rec)
    return out


def _dev_at(eps: float, Z: int, frac: float, n: float) -> float:
    """``J_r,disc / J_r,cont - 1`` of the 1-DOF ring at ``eps`` (``delta_r = 1``, ``s = 2 (1 - 2 eps)``); NaN when
    no ball is inside the load zone at this phase (the ring cannot carry a load at this ``eps``)."""
    psi = azimuths(Z, frac)
    ring = ring_load_distribution(1.0, psi_rad=psi, K_n=1.0, n=n, clearance_m=2.0 * (1.0 - 2.0 * eps))
    q = float(ring["Q_N"].max())
    return ring["Fr_N"] / (Z * q) / _j_cont(eps, n) - 1.0 if q > 0.0 else math.nan


def band(n: float = 1.5) -> list[dict]:
    """N2b records, one per ``(Z, eps)``: the deviation over the phase (1-DOF ring at fixed ``eps``).

    ``Z`` of ``N2_Z_BAND``. Fields: ``Z``, ``eps``, ``psi_l_deg``, ``N_zone``, ``dev_phase0``, ``dev_min``,
    ``dev_max``, ``half_width`` (``(max - min)/2``), ``dev_abs_max`` (two-sided; inf when a phase has no ball in the
    zone), ``dev_unsafe`` (``min(dev_min, 0)``: the continuous ``J_r`` too large, i.e. ``Q_max`` underestimated).
    """
    out = []
    for Z in N2_Z_BAND:
        for psi_l in N2_PSI_L_DEG:
            eps = 0.5 * (1.0 - math.cos(math.radians(psi_l)))
            d = [_dev_at(eps, Z, i / (N2_PHASES - 1), n) for i in range(N2_PHASES)]
            ok = [x for x in d if math.isfinite(x)]
            out.append({"Z": Z, "eps": eps, "psi_l_deg": psi_l, "N_zone": Z * psi_l / 180.0, "dev_phase0": d[0],
                        "dev_min": min(ok), "dev_max": max(ok), "half_width": 0.5 * (max(ok) - min(ok)),
                        "dev_unsafe": min(min(ok), 0.0) if len(ok) == len(d) else -math.inf,
                        "dev_abs_max": max(abs(x) for x in d) if len(ok) == len(d) else math.inf,
                        "phases_without_ball": len(d) - len(ok)})
    return out


def n_zone_limits(records: list[dict], n_key: str, dev_key: str) -> dict:
    """``{tol: N}``: the smallest ``N_zone`` such that every record with ``N_zone >= N`` has ``|dev| <= tol``
    (``N2_TOLERANCES``); ``inf`` if none. ``dev_key`` holds ``|dev|`` or a signed deviation."""
    recs = sorted(records, key=lambda r: r[n_key])
    out = {}
    for tol in N2_TOLERANCES:
        limit = math.inf
        for r in reversed(recs):                   # walk down from the largest N_zone while the tail stays inside
            if not abs(r[dev_key]) <= tol:
                break
            limit = r[n_key]
        out[tol] = limit
    return out


def band_table(records: list[dict], edges=tuple(range(0, 17))) -> list[dict]:
    """Band half-width and largest ``|dev|`` against ``N_zone`` (bins ``[e_k, e_k+1)``), over all ``Z`` and phases."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = [r for r in records if lo <= r["N_zone"] < hi]
        if rows:
            out.append({"N_zone_from": lo, "N_zone_to": hi, "n": len(rows),
                        "half_width_max": max(r["half_width"] for r in rows),
                        "dev_abs_max": max(r["dev_abs_max"] for r in rows)})
    return out


def axisforge_in_band(n1_dir: Path, n: float = 1.5) -> list[dict]:
    """Every AxisForge N1 case (phase 0) against the r03 band at its ``Z`` and ``eps``: ``R1`` (``J_r / J_r,cont - 1``
    of the judge) inside ``[dev_min, dev_max]`` over the phase within ``TOL_BAND``, and equal to the phase-0 member.

    Reads ``s001_judge.csv`` of the N1 level folder (run N1 first).
    """
    path = Path(n1_dir) / "s001_judge.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: N2b checks the AxisForge N1 points; run level N1 first")
    out = []
    for k in read_records_csv(path, text_fields=("case_id", "family", "level", "kind"), bool_fields=("judged",)):
        if not k["judged"] or k["s_um"] == 0.0:
            continue
        Z, eps = int(k["Z"]), float(k["epsilon"])
        d = [_dev_at(eps, Z, i / (N2_PHASES - 1), n) for i in range(N2_PHASES)]
        ok = [x for x in d if math.isfinite(x)]
        r1 = float(k["R1_rel_to_continuous"])
        out.append({"case_id": k["case_id"], "Z": Z, "eps": eps, "N_zone": float(k["N_zone"]), "R1": r1,
                    "dev_min": min(ok), "dev_max": max(ok), "dev_phase0": d[0],
                    "outside": max(min(ok) - r1, r1 - max(ok), 0.0), "phase0_err": abs(r1 - d[0])})
    return out


def st5_table(cases: list[dict]) -> list[dict]:
    """N2c: ``St / 5`` per envelope, clearance group and ``P / C`` (min..max over the group limits), from the solved
    AxisForge cases of the level (phase 0, the largest ``St`` over the phase when N2a confirms it)."""
    out = {}
    for c in cases:
        if "St_over_5" not in c:
            continue
        key = (c["envelope"], c["clearance_group"], c["P_over_C"])
        r = out.setdefault(key, {"envelope": c["envelope"], "Z": c["Z"], "Dw_mm": c["Dw_mm"],
                                 "clearance_group": c["clearance_group"], "P_over_C": c["P_over_C"],
                                 "s_um_min": c["s_um"], "s_um_max": c["s_um"], "St5_min": c["St_over_5"],
                                 "St5_max": c["St_over_5"], "C_kN": c["C_N"] / 1e3, "C0_kN": c["C0_N"] / 1e3,
                                 "C_catalogue_kN": c["C_catalogue_kN"], "C0_catalogue_kN": c["C0_catalogue_kN"]})
        r.update(s_um_min=min(r["s_um_min"], c["s_um"]), s_um_max=max(r["s_um_max"], c["s_um"]),
                 St5_min=min(r["St5_min"], c["St_over_5"]), St5_max=max(r["St5_max"], c["St_over_5"]))
    return list(out.values())


def analyses(fam, level, out: dict, results: Path) -> tuple[dict, list[dict]]:
    """The r03 analyses of N2 beside the level's AxisForge cases: ``({table name: records}, criteria rows)``.

    Criteria: B1 every AxisForge N1 point inside the r03 band (``TOL_BAND``) and equal to its phase-0 member;
    B2 the A3 limit of ``application`` equals the 5 % limit of this run; R3 phase of the largest ``St``; R4 1-DOF
    against 2-DOF ring; R5 the ``N_zone`` limits (2, 5, 10 %); R6 where ``St <= 5`` holds (N2c).
    """
    n = fam.n
    sweep = phase_sweep(n)
    pmax = phase_of_max(sweep)
    bnd = band(n)
    lim_1 = n_zone_limits(bnd, "N_zone", "dev_abs_max")
    lim_2 = n_zone_limits(sweep, "N_zone_2dof", "dev_2dof")
    lim_u = n_zone_limits(bnd, "N_zone", "dev_unsafe")
    limits = [{"tol": t, "N_zone_1dof_band": lim_1[t], "N_zone_2dof_sweep": lim_2[t],
               "N_zone_limit": max(lim_1[t], lim_2[t]) if math.isfinite(lim_2[t]) else lim_1[t],
               "N_zone_unsafe_side": lim_u[t]} for t in N2_TOLERANCES]
    af = axisforge_in_band(Path(results) / fam.name / "N1", n)
    table = st5_table(out["cases"])
    rows = []

    def add(cid, what, ok, detail):
        rows.append({"family": fam.name, "level": level.name, "id": cid, "what": what,
                     "verdict": "PASS" if ok is True else "FAIL" if ok is False else "RECORD", "detail": detail})
    outside, p0 = max(a["outside"] for a in af), max(a["phase0_err"] for a in af)
    add("B1", "AxisForge N1 points (phase 0) inside the r03 band over the phase, = its phase-0 member",
        outside <= TOL_BAND and p0 <= TOL_BAND, f"{len(af)} points; max outside {outside:.1e}, max |R1 - dev(0)| {p0:.1e}")
    a3 = next(r["N_zone_limit"] for r in limits if r["tol"] == 0.05)
    add("B2", "A3 limit of application.py = N_zone limit at 5 % of this run (rounded up, within 0.05)",
        0.0 <= Rules.A3_N_ZONE_LIMIT - a3 <= 0.05 and not Rules.A3_PROVISIONAL,
        f"application {Rules.A3_N_ZONE_LIMIT:g} (provisional {Rules.A3_PROVISIONAL}); run {a3:.2f}")
    for tag in ("1dof", "2dof"):
        at0 = sum(r[f"max_at_phase0_{tag}"] for r in pmax)
        add("R3", f"phase of the largest St ({tag} ring)", None,
            f"phase 0 on {at0}/{len(pmax)} (Z, s_hat); otherwise at psi_0/(pi/Z) = "
            f"{sorted({r[f'max_phase_frac_{tag}'] for r in pmax if not r[f'max_at_phase0_{tag}']})}")
    mid = [r for r in sweep if 0.0 < r["phase_frac"] < 1.0]
    add("R4", "1-DOF ring (r03, H6 of D1) against the 2-DOF balance, off the symmetric phases", None,
        f"max |transverse| {max(abs(r['transverse_over_Fr']) for r in mid):.3f} F_r; "
        f"|St_1DOF/St_2DOF - 1| max {max(abs(r['St'] / r['St_2dof'] - 1) for r in mid):.2%}; "
        f"2-DOF converged {sum(r['converged_2dof'] for r in sweep)}/{len(sweep)}, "
        f"max residual {max(r['residual_2dof'] for r in sweep):.1e}")
    add("R5", "N_zone above which |J_r,disc/J_r,cont - 1| <= tol over all phases and Z 6-12", None,
        "; ".join(f"{r['tol']:.0%}: {r['N_zone_limit']:.2f} (1-DOF band {r['N_zone_1dof_band']:.2f}, 2-DOF Z 6-12 "
                  f"{r['N_zone_2dof_sweep']:.2f}; unsafe side only {r['N_zone_unsafe_side']:.2f})" for r in limits))
    inside = [t for t in table if t["St5_max"] <= 1.0]
    add("R6", "N2c: St <= 5 (St/5 <= 1 at both group limits)", None,
        f"{len(inside)}/{len(table)} cells (envelope x group x P/C)")
    tables = {"s001_N2a_phase": sweep, "s001_N2a_phase_of_max": pmax, "s001_N2b_band": bnd,
              "s001_N2b_band_table": band_table(bnd), "s001_N2b_limits": limits, "s001_N2b_axisforge": af,
              "s001_N2c_St5_table": table}
    return tables, rows
