"""Comparator of v302: a solved elliptical EHL contact against the Nijenbanning et al. 1994 Table 2 films (README section 6).

The printed films are in micrometres for the printed ``R_x`` and ``F``; they are made dimensionless as ``H = h R_x / a_x^2`` with the
Hertz scales of the printed contact (``printed_scales``) and compared with the ``H`` of the solve, which is invariant under the geometric
similarity of ``construction.system``. The reference is the finest level (8, 257 x 1025 nodes); the level of the same ``dX`` is a RECORD
row. Judged on the judged grid (``JUDGED_N_X``) only; everything else RECORD.
"""
from __future__ import annotations

import math

from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import (
    dowson_higginson_density, film_scalings, nijenbanning)

from . import literature
from .construction import KwehCase, printed_scales

__all__ = ["check", "TOL_HC", "TOL_HM", "LOAD_TOL", "JUDGED_N_X", "REFERENCE_LEVEL"]

TOL_HC = 0.03          # [-] H_c vs the level-8 film (the paper's own level 7 is 0.4 % (A) and 1.1 % (B) from it; "about 1 %", p. 219)
TOL_HM = 0.05          # [-] H_m (the paper's level 7 is 0.9 % (A) and 1.2 % (B) from level 8)
LOAD_TOL = 1e-5        # [-] |sum p h^2 / load - 1| of the precondition C0
JUDGED_N_X = 129       # [-] nodes along X of the judged grid: the paper's level 7 (dX 1/32 half-widths)
REFERENCE_LEVEL = "8"  # the paper's finest level, 257 x 1025


def check(result, case: KwehCase) -> list[dict]:
    """Comparison records of one solved elliptical EHL contact against the Table 1 and Table 2 rows of ``case``.

    * C0 converged and ``|load error| <= 1e-5`` (precondition);
    * C1 ``H_c`` within 3 % and C2 ``H_m`` within 5 % of the paper's level 8;
    * I1 ``alpha p_h`` against the printed ``alpha_bar`` (RECORD: the paper derives it with its own Hertz fits, 0.3 % from the exact
      ellipse);
    * S1, S2 ``H_c``, ``H_m`` against the paper's level of the same ``dX`` (RECORD); K1, K2 against the values of Kweh et al.
      printed in Table 2 (RECORD: Kweh's ``h_cen`` is 6 % below level 8 in case A, finding RH-LU-04, and 0.7 % in case B);
    * F1 Nijenbanning Eq. (9) central film with the same ``M``, ``L``, ``D`` (r301, density correction as Canzi Eq. 11), RECORD.

    Judged for ``n_x = JUDGED_N_X``; otherwise RECORD.

    Raises
    ------
    ValueError
        If ``result`` is a line contact.
    """
    if result.contact.geometry.line:
        raise ValueError("v302.check takes a point (elliptical) contact")
    g, hz = result.grid, result.hertz
    n_x, n_y = g.X.shape
    judged = n_x == JUDGED_N_X
    R_x, a_x = printed_scales(case)
    to_H = lambda h_um: h_um * 1e-6 * R_x / a_x**2          # noqa: E731  the printed film in the Hertz scaling (printed scales)
    ref = {q: to_H(v) for q, v in literature.films(case.case, REFERENCE_LEVEL).items()}
    common = {"case": "v302", "system": case.name, "n_x": n_x, "n_y": n_y, "dX": g.h / result.a_x, "converged": result.converged,
              "iterations": result.iterations, "err_load": result.err_load, "inlet_reach": result.inlet_reach,
              "set_rtol_pressure": result.settings["rtol_pressure"], "set_rtol_interference": result.settings["rtol_interference"],
              "set_max_it_pressure": result.settings["max_it_pressure"], "judged_grid": judged}

    def row(cid, quantity, measured, reference, tol, source):
        err = measured / reference - 1.0 if reference else measured
        verdict = ("PASS" if abs(err) <= tol else "MISS") if (judged and tol is not None) else "RECORD"
        return {**common, "id": cid, "quantity": quantity, "measured": measured, "reference": reference, "rel_err": err,
                "tol": math.nan if tol is None else tol, "verdict": verdict, "source": source}

    ok = result.converged and abs(result.err_load) <= LOAD_TOL
    rows = [{**common, "id": "C0", "quantity": "err_load", "measured": result.err_load, "reference": 0.0, "rel_err": result.err_load,
             "tol": LOAD_TOL, "source": "README section 6", "verdict": ("PASS" if ok else "MISS") if judged else "RECORD"}]
    src = f"Nijenbanning1994 Table 2 case {case.case} (printed p. 220)"
    rows.append(row("C1", "H_c", result.H_c, ref["h_cen"], TOL_HC, f"{src}, level {REFERENCE_LEVEL}"))
    rows.append(row("C2", "H_m", result.H_m, ref["h_min"], TOL_HM, f"{src}, level {REFERENCE_LEVEL}"))
    rows.append(row("I1", "alpha_bar", case.alpha * hz.p0_Pa, literature.printed(case.case, "alpha_bar"), None, "Nijenbanning1994 Table 1"))
    level = literature.level_of(n_x)
    if level is not None:
        same = literature.films(case.case, level)
        rows.append(row("S1", "H_c", result.H_c, to_H(same["h_cen"]), None, f"{src}, level {level} (same dX)"))
        rows.append(row("S2", "H_m", result.H_m, to_H(same["h_min"]), None, f"{src}, level {level} (same dX)"))
    kweh = literature.films(case.case, "Kweh")
    rows.append(row("K1", "H_c", result.H_c, to_H(kweh["h_cen"]), None, f"{src}, Kweh et al."))
    rows.append(row("K2", "H_m", result.H_m, to_H(kweh["h_min"]), None, f"{src}, Kweh et al."))
    U_mean = result.eta_ref * result.u_mean / (2.0 * hz.E_star_Pa * result.R_x)
    fit = nijenbanning(M=literature.printed(case.case, "M"), L=literature.printed(case.case, "L"), D=case.D)["H_cen"]
    h_fit = fit * result.R_x * (2.0 * U_mean) ** 0.5 / dowson_higginson_density(hz.p0_Pa)
    rows.append(row("F1", "H_c", result.H_c, film_scalings(h_m=h_fit, R_x_m=result.R_x, s_x_ref_m=result.a_x, U_mean=U_mean)["H_venner"],
                    None, "r301 nijenbanning Eq. (9), density as Canzi Eq. (11)"))
    return rows
