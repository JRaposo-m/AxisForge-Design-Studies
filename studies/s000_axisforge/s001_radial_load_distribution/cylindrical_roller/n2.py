"""N2 of the cylindrical roller family: the phase of the roller set and the limit of the continuous ring (D5).

As the deep groove N2 (``deep_groove.n2``, whose ``azimuths``, ``solve_2dof``, ``n_zone_limits``, ``band_table`` and
``st5_table`` are reused), with the roller's own law instead of a power. Dimensionless (derivation D5): lengths over
``delta_p = 0.0007 D_we``, loads over ``c_L delta_p^(10/9)``, so the element law is ``Q = Phi(u)``, the clearance
``s = 2 s_hat_p`` and ``F_r = Z F_hat``. Because the law is not a power the result depends on ``F_hat`` too: three
values (``N2_F_HAT``, the concept review section 4).

- N2a (:func:`phase_sweep`): ``psi_0`` in ``[0, pi/Z]`` for the ``Z`` of N1 and 24, 30 (``N2_Z_BAND``), ``s_hat_p`` grid, ``F_hat`` of
  ``N2_F_HAT``: ``St`` with r03's 1-DOF ring and the 2-DOF ring (``deep_groove.n2.solve_2dof`` with ``law``); law: the
  continuous ``Phi`` (:func:`phi_fast`), so the deviation from the continuous ring is the finite ``Z`` alone.
- N2b (:func:`band`): per ``(Z, F_hat, s_hat_p)`` the deviation ``J_r,disc / J_r,cont - 1`` (1-DOF, as the ball
  N2b) over the phase against ``N_zone = Z psi_l / pi`` of the continuous ring (r03 ``ring_roller``, phase-free);
  :func:`ball_band` the same procedure with the ball law ``u^(3/2)`` and :func:`compare_ball_band` the two at equal
  ``N_zone`` (the deep groove N2b band is at fixed ``eps`` on a ``psi_l`` grid, Z 6-30: below ``N_zone`` 4 it is not
  the same quantity, close review I-1).
- B1 (:func:`axisforge_in_band`): every AxisForge N1 point (phase 0) against its own band, computed with the
  40-lamina law (:func:`lamina_phi`, = AxisForge's law by C7a) at its ``(Z, s_hat_p, F_hat)``.
- N2c: the AxisForge cases of the level (``levels.cases_n2``) and ``st5_table``.
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
from axisforge.outputs._format import read_records_csv
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from studies.r00_analytical_references.r03_load_zone import (K_LIGHT_ROLLER, phi_roller, ring_roller,
                                                              solve_ring_displacement)

from ..deep_groove.n2 import _forces, azimuths, band_table, n_zone_limits, solve_2dof
from ..evaluation import TOL_B1
from .inputs import INPUTS

N2_F_HAT, N2_PHASES, N2_S_HAT_P = INPUTS.n2_F_hat, INPUTS.n2_phases, INPUTS.n2_s_hat_p
N2_TOLERANCES, N2_Z_BAND = INPUTS.n2_tolerances, INPUTS.n2_Z_band

_A = 10.0 / 9.0
_U0 = 2.0 - 2.0 * math.log(2.0)   # heavy-load offset of Phi (review of D5, N-1)


@functools.lru_cache(maxsize=1)
def _phi_table():
    u = np.geomspace(1e-7, 1e4, 1100)
    return PchipInterpolator(np.log(u), np.log(phi_roller(u)))


def phi_fast(u):
    """``Phi(u)`` of r03 ``phi_roller`` through a monotone cubic in ``ln u`` (1100 nodes, ``1e-7 <= u <= 1e4``; within
    1e-7 of ``phi_roller``, tested), ``K_LIGHT_ROLLER u^(29/18)`` below and ``(u - u_0)^(10/9)`` above; 0 for
    ``u <= 0``. Needed because the ring solves call the law many thousand times (one quadrature each is too slow)."""
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    lo, hi = (u > 0.0) & (u < 1e-7), u > 1e4
    mid = (u >= 1e-7) & ~hi
    out[lo] = K_LIGHT_ROLLER * u[lo] ** (29.0 / 18.0)
    out[mid] = np.exp(_phi_table()(np.log(u[mid])))
    out[hi] = (u[hi] - _U0) ** _A
    return out


@functools.lru_cache(maxsize=1)
def _energy_table():
    u = np.geomspace(1e-7, 1e4, 20000)
    head = K_LIGHT_ROLLER * u[0] ** (47.0 / 18.0) / (47.0 / 18.0)       # int_0^u0 of the light-load limit
    return PchipInterpolator(np.log(u), np.log(head + cumulative_trapezoid(phi_fast(u), u, initial=0.0)))


def energy_fast(u):
    """Elastic energy of one roller, ``Psi(u) = int_0^u Phi`` (units of D5), for the potential of the 2-DOF ring
    (``deep_groove.n2.solve_2dof``, ``energy=``): trapezoid on 20 000 nodes in ``ln u`` of :func:`phi_fast`, monotone
    cubic in ``ln u``; ``(u - u_0)^(19/9) / (19/9)`` continued above 1e4. Only the minimiser uses it (the balance
    is polished on the forces)."""
    u = np.asarray(u, dtype=float)
    out = np.zeros_like(u)
    mid = (u > 0.0) & (u <= 1e4)
    out[mid] = np.exp(_energy_table()(np.log(np.clip(u[mid], 1e-7, None))))
    hi = u > 1e4
    out[hi] = np.exp(_energy_table()(np.log(1e4))) + ((u[hi] - _U0) ** (19 / 9) - (1e4 - _U0) ** (19 / 9)) / (19 / 9)
    return out


def lamina_phi(u, n_s: int = 40):
    """The ISO lamina law in the units of D5: ``Q / (c_L delta_p^(10/9)) = mean_k max(u - g(xi_k), 0)^(10/9)``,
    ``xi_k`` the ``n_s`` lamina midpoints on (-1, 1), ``g = -ln(1 - xi^2)`` (Eqs (36), (37), (41), (42)); AxisForge's
    law of one roller divided by ``c_L delta_p^(10/9)`` (C7a), vectorised."""
    xi = -1.0 + (np.arange(n_s) + 0.5) * 2.0 / n_s
    g = -np.log1p(-xi * xi)
    u = np.asarray(u, dtype=float)
    return np.mean(np.clip(u[..., None] - g, 0.0, None) ** _A, axis=-1)


def _one(Z: int, frac: float, s_hat_p: float, F_hat: float, law) -> dict:
    """1-DOF ring (r03) at one phase: ``St`` (actual ``Q_max``), ``eps``, transverse force, displacement."""
    psi = azimuths(Z, frac)
    r = solve_ring_displacement(Z * F_hat, psi_rad=psi, K_n=1.0, n=_A, clearance_m=2.0 * s_hat_p, law=law)
    return {"St": float(np.max(r["Q_N"])) / F_hat, "eps": r["epsilon"], "u_r": r["delta_r_m"],
            "transverse_over_Fr": _forces(r["Q_N"], psi)[1] / (Z * F_hat), "psi": psi}


@functools.lru_cache(maxsize=None)
def _cont(s_hat_p: float, F_hat: float) -> dict:
    return ring_roller(s_hat_p, F_hat)


def phase_sweep() -> list[dict]:
    """N2a and N2b records, one per ``(Z, F_hat, s_hat_p, psi_0)`` (law ``phi_fast``).

    Fields: ``Z``, ``F_hat``, ``s_hat_p``, ``phase_frac``; continuous ring: ``St_cont``, ``eps_cont``, ``N_zone``
    (``Z psi_l / pi``); 1-DOF: ``St``, ``eps``, ``transverse_over_Fr``, ``dev = St_cont / St - 1``
    (``J_r,disc / J_r,cont - 1``); 2-DOF: ``St_2dof``, ``theta_2dof_deg``, ``converged_2dof``, ``residual_2dof``.
    """
    out = []
    for F_hat in N2_F_HAT:
        for s_hat_p in N2_S_HAT_P:
            c = _cont(s_hat_p, F_hat)
            for Z in N2_Z_BAND:
                for i in range(N2_PHASES):
                    frac = i / (N2_PHASES - 1)
                    one = _one(Z, frac, s_hat_p, F_hat, phi_fast)
                    two = solve_2dof(Z * F_hat, one["psi"], n=_A, clearance=2.0 * s_hat_p, guess=one["u_r"],
                                     law=phi_fast, energy=energy_fast)
                    st2 = float(np.max(two["Q_N"])) / F_hat
                    out.append({"Z": Z, "F_hat": F_hat, "s_hat_p": s_hat_p, "phase_frac": frac,
                                "St_cont": c["St"], "eps_cont": c["epsilon"], "N_zone": Z * c["psi_l_rad"] / math.pi,
                                "St": one["St"], "eps": one["eps"], "transverse_over_Fr": one["transverse_over_Fr"],
                                "dev": c["St"] / one["St"] - 1.0, "St_2dof": st2, "dev_2dof": c["St"] / st2 - 1.0,
                                "theta_2dof_deg": two["theta_deg"], "converged_2dof": two["converged"],
                                "residual_2dof": two["residual"]})
    return out


def band(sweep: list[dict]) -> list[dict]:
    """Per ``(Z, F_hat, s_hat_p)``: ``N_zone``, ``dev_phase0``, ``dev_min``, ``dev_max``, ``half_width``,
    ``dev_abs_max`` over the phase (1-DOF), and the phase of the largest 2-DOF ``St`` (``max_at_phase0``,
    ``St_spread_2dof``)."""
    groups: dict[tuple, list[dict]] = {}
    for r in sweep:
        groups.setdefault((r["Z"], r["F_hat"], r["s_hat_p"]), []).append(r)
    out = []
    for (Z, F_hat, s_hat_p), rows in groups.items():
        d = [r["dev"] for r in rows]
        top = max(rows, key=lambda r: r["St_2dof"])
        out.append({"Z": Z, "F_hat": F_hat, "s_hat_p": s_hat_p, "N_zone": rows[0]["N_zone"], "dev_phase0": d[0],
                    "dev_min": min(d), "dev_max": max(d), "half_width": 0.5 * (max(d) - min(d)),
                    "dev_abs_max": max(abs(x) for x in d), "max_phase_frac_2dof": top["phase_frac"],
                    "max_at_phase0_2dof": rows[0]["St_2dof"] >= top["St_2dof"] * (1.0 - 1e-9),
                    "St_spread_2dof": top["St_2dof"] / min(r["St_2dof"] for r in rows) - 1.0})
    return out


def limits(bnd: list[dict]) -> list[dict]:
    """``N_zone`` above which ``|J_r,disc / J_r,cont - 1| <= tol`` over every phase and ``Z`` (``n_zone_limits``),
    per ``F_hat`` and over all ``F_hat``."""
    out = []
    for F_hat in N2_F_HAT:
        lim = n_zone_limits([r for r in bnd if r["F_hat"] == F_hat], "N_zone", "dev_abs_max")
        out.append({"F_hat": F_hat, **{f"N_zone_{t:g}": lim[t] for t in N2_TOLERANCES}})
    # over all F_hat (0.1-2; N1 reaches 0.015): the largest limit of the parts, an upper bound of the union limit within
    # one grid step (n_zone_limits on the merged records would depend on the order of records with equal N_zone, e.g.
    # s = 0 of one Z at every F_hat)
    out.append({"F_hat": "all", **{f"N_zone_{t:g}": max(r[f"N_zone_{t:g}"] for r in out) for t in N2_TOLERANCES}})
    return out


def ball_band() -> list[dict]:
    """The band of :func:`band` with the ball law ``Q = u^(3/2)`` (1-DOF, ``N2_Z_BAND``, ``N2_S_HAT_P``, the phases):
    a power law has no load scale, so one ``F_hat`` (1) covers every load; the continuous reference is r03's
    continuous ring (``solve_ring_displacement(continuous=True)``, Eq. 7.20) at the same ``s``, ``F_r``. Fields as
    :func:`band` (``F_hat`` = 1)."""
    out = []
    for s_hat_p in N2_S_HAT_P:
        for Z in N2_Z_BAND:
            c = solve_ring_displacement(float(Z), psi_rad=azimuths(Z, 0.0), K_n=1.0, n=1.5, clearance_m=2.0 * s_hat_p,
                                        continuous=True)
            st_cont = 1.0 / c["J_r"]
            dev = [st_cont / _one(Z, i / (N2_PHASES - 1), s_hat_p, 1.0, _ball_law)["St"] - 1.0
                   for i in range(N2_PHASES)]
            out.append({"Z": Z, "F_hat": 1.0, "s_hat_p": s_hat_p, "N_zone": Z * c["psi_l_rad"] / math.pi,
                        "dev_phase0": dev[0], "dev_min": min(dev), "dev_max": max(dev),
                        "half_width": 0.5 * (max(dev) - min(dev)), "dev_abs_max": max(abs(x) for x in dev)})
    return out


def _ball_law(u):
    return np.clip(np.asarray(u, dtype=float), 0.0, None) ** 1.5


def compare_ball_band(bnd: list[dict], ball: list[dict]) -> list[dict]:
    """Band half-width and largest ``|dev|`` per ``N_zone`` bin (``band_table``): rollers per ``F_hat`` beside the
    balls of :func:`ball_band` (same procedure)."""
    out = []
    for b in band_table(ball):
        lo, hi = b["N_zone_from"], b["N_zone_to"]
        row = {"N_zone_from": lo, "N_zone_to": hi, "ball_half_width_max": b["half_width_max"],
               "ball_dev_abs_max": b["dev_abs_max"]}
        for F_hat in N2_F_HAT:
            t = [r for r in band_table([x for x in bnd if x["F_hat"] == F_hat]) if r["N_zone_from"] == lo]
            row[f"roller_half_width_max_F{F_hat:g}"] = t[0]["half_width_max"] if t else math.nan
            row[f"roller_dev_abs_max_F{F_hat:g}"] = t[0]["dev_abs_max"] if t else math.nan
        out.append(row)
    return out


def axisforge_in_band(n1_dir: Path) -> list[dict]:
    """Every AxisForge N1 case with ``s > 0`` against its own r03 band (1-DOF, ``N2_PHASES`` phases, law
    :func:`lamina_phi` with the case's ``n_s``): the AxisForge ``St`` equals the phase-0 member (``TOL_B1``,
    relative), hence lies inside the band. Deviations are against the continuous ring (``St_cont`` of the N1 judge).
    The ``s = 0`` points are skipped (no clearance: the band of the zero-clearance ring is N0's F12)."""
    path = Path(n1_dir) / "s001_judge.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path}: B1 checks the AxisForge N1 points; run level N1 first")
    cases = {c["case_id"]: c for c in read_records_csv(Path(n1_dir) / "s001_cases.csv",
                                                        text_fields=("case_id", "family", "level", "envelope",
                                                                     "clearance", "gap_over_dwe", "rules_failed",
                                                                     "St_band", "C_source", "C0_source"))}
    out = []
    for k in read_records_csv(path, text_fields=("case_id", "family", "level", "kind", "roller_law"),
                              bool_fields=("judged",)):
        if not k["judged"] or k["s_um"] == 0.0:
            continue
        Z, s_hat_p, F_hat, n_s = int(k["Z"]), float(k["s_hat_p"]), float(k["F_hat"]), int(cases[k["case_id"]]["n_s"])
        law = functools.partial(lamina_phi, n_s=n_s)
        st = [_one(Z, i / (N2_PHASES - 1), s_hat_p, F_hat, law)["St"] for i in range(N2_PHASES)]
        af = float(k["St_AF"])
        dev = [float(k["St_cont"]) / x - 1.0 for x in st]
        out.append({"case_id": k["case_id"], "Z": Z, "s_hat_p": s_hat_p, "F_hat": F_hat, "N_zone": float(k["N_zone"]),
                    "dev_AF": float(k["St_cont"]) / af - 1.0, "dev_min": min(dev), "dev_max": max(dev),
                    "phase0_err": abs(st[0] / af - 1.0),
                    "outside": max(min(st) / af - 1.0, af / max(st) - 1.0, 0.0)})
    return out


def analyses(fam, level, out: dict, results: Path) -> tuple[dict, list[dict]]:
    """The r03 analyses of the roller N2 beside its AxisForge cases: ``({table: records}, criteria rows)``.

    B1 every AxisForge N1 point = its phase-0 member and inside its band; R3 phase of the largest ``St`` (2-DOF);
    R4 1-DOF against 2-DOF; R5 the ``N_zone`` limits per ``F_hat``; R13 the band against the ball band at equal
    ``N_zone``; R6 where ``St <= 5`` holds (N2c).
    """
    from ..deep_groove.n2 import st5_table
    sweep = phase_sweep()
    bnd = band(sweep)
    lims = limits(bnd)
    balls = ball_band()
    comp = compare_ball_band(bnd, balls)
    af = axisforge_in_band(Path(results) / fam.name / "N1")
    table = st5_table(out["cases"])
    rows = []

    def add(cid, what, ok, detail):
        rows.append({"family": fam.name, "level": level.name, "id": cid, "what": what,
                     "verdict": "PASS" if ok is True else "FAIL" if ok is False else "RECORD", "detail": detail})
    outside, p0 = max(a["outside"] for a in af), max(a["phase0_err"] for a in af)
    add("B1", "AxisForge N1 points (phase 0, s > 0) = phase-0 member of their r03 band (40-lamina law)",
        outside <= TOL_B1 and p0 <= TOL_B1, f"{len(af)} points; max outside {outside:.1e}, max phase-0 error {p0:.1e}")
    at0 = sum(r["max_at_phase0_2dof"] for r in bnd)
    add("R3", "phase of the largest St (2-DOF ring, law Phi)", None,
        f"phase 0 on {at0}/{len(bnd)} (Z, F_hat, s_hat_p); otherwise at psi_0/(pi/Z) = "
        f"{sorted({r['max_phase_frac_2dof'] for r in bnd if not r['max_at_phase0_2dof']})}")
    mid = [r for r in sweep if 0.0 < r["phase_frac"] < 1.0]
    add("R4", "1-DOF ring (r03) against the 2-DOF balance, off the symmetric phases", None,
        f"max |transverse| {max(abs(r['transverse_over_Fr']) for r in mid):.3f} F_r; |St_1DOF/St_2DOF - 1| max "
        f"{max(abs(r['St'] / r['St_2dof'] - 1) for r in mid):.2%}; 2-DOF converged "
        f"{sum(r['converged_2dof'] for r in sweep)}/{len(sweep)}")
    add("R5", "N_zone above which |J_r,disc/J_r,cont - 1| <= tol over all phases and Z, per F_hat", None,
        "; ".join(f"F_hat {r['F_hat']}: " + ", ".join(f"{t:.0%} {r[f'N_zone_{t:g}']:.2f}" for t in N2_TOLERANCES)
                  for r in lims))
    full = [r for r in comp if all(math.isfinite(r[f"roller_half_width_max_F{f:g}"]) for f in N2_F_HAT)]
    add("R13", "band half-width, rollers (per F_hat) / balls (same procedure, law u^1.5), at equal N_zone", None,
        "; ".join(f"N_zone {r['N_zone_from']:g}-{r['N_zone_to']:g}: balls {r['ball_half_width_max']:.1%}, rollers "
                  + "/".join(f"{r[f'roller_half_width_max_F{f:g}']:.1%}" for f in N2_F_HAT) for r in full[:8]))
    inside = [t for t in table if t["St5_max"] <= 1.0]
    add("R6", "N2c: St <= 5 (St/5 <= 1 at both group limits)", None, f"{len(inside)}/{len(table)} cells "
        "(envelope x group x P/C)")
    return {"s001_N2_phase": sweep, "s001_N2_band": bnd, "s001_N2_limits": lims, "s001_N2_ball_band": balls,
            "s001_N2_band_vs_ball": comp,
            "s001_N2_axisforge": af, "s001_N2c_St5_table": table}, rows
