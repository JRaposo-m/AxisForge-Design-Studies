"""Comparator of v303: a solved line EHL contact (periodic strip) against the Venner and Bos 1994 Table 1 films (README section 6).

The film is read in the Hertz scaling ``H = h R_x / a^2`` with ``a`` the half-width of the line contact (Venner and Bos 1994
p. 156). The reference is the book's finest level (28673 nodes, the converged film, ``dX`` 5.5/28672); the film of the book's own
level at the same ``dX`` is a RECORD row. Judged on the judged grid (``JUDGED_N_X`` x ``JUDGED_N_Y``) only; everything else RECORD.
"""
from __future__ import annotations

import math

import numpy as np

from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import (
    film_scalings, moes, pan_hamrock)

from . import literature
from .construction import LineCase

__all__ = ["check", "TOL_HC", "TOL_HM", "TOL_UNIFORM", "LOAD_TOL", "JUDGED_N_X", "JUDGED_N_Y", "REFERENCE_N_X"]

TOL_HC = 0.02          # [-] H_c vs the converged book film (the book's level 5 is 1.9 % off its level 12, level 6 0.4 %)
TOL_HM = 0.03          # [-] H_m (the book's level 5 is 3.9 % off level 12 at D-H: level 5 cannot be the judged grid)
TOL_UNIFORM = 1e-3     # [-] max |P(i, j) - mean_j P(i, :)|: a line must not vary along its axis
LOAD_TOL = 1e-5        # [-] |sum p h^2 / load - 1| of the precondition C0
JUDGED_N_X, JUDGED_N_Y = 449, 16    # judged grid (LD-3): dX 5.5/448 half-widths, the book's level 6
REFERENCE_N_X = 28673               # the book's finest level (level 12), the converged reference
_PRINTED_P_H = 5e6                  # [Pa] half unit of the printed p_h (1.05 GPa, three significant digits)


def check(result, case: LineCase) -> list[dict]:
    """Comparison records of one solved line EHL contact against the Venner and Bos Table 1 rows of ``case``.

    * C0 converged and ``|load error| <= 1e-5`` (precondition);
    * C1 ``H_c`` within 2 % and C2 ``H_m`` within 3 % of the book's finest level (converged film), for the lubricant of
      ``case`` (the Dowson-Higginson system, and the incompressible one, C4 of the README, with the same ids);
    * C3 uniformity along the strip axis: ``max |P(i, j) - mean_j P(i, :)| / p_h`` within 1e-3;
    * I2 ``p_h`` against the printed 1.05 GPa (the construction is the case);
    * S1, S2 ``H_c``, ``H_m`` against the book's level of the same ``dX`` (RECORD; level 6's D-H ``H_m`` is a misprint and is
      absent); F1 Moes line (with the Dowson-Higginson correction), F2 Pan-Hamrock Eq. (20) central film, RECORD.

    Judged at ``n_x`` x ``n_y`` = 449 x 16; otherwise RECORD.

    Raises
    ------
    ValueError
        If ``result`` is not a line contact solve.
    """
    if not result.contact.geometry.line:
        raise ValueError("v303.check takes a line contact; a point contact is v301")
    g, hz = result.grid, result.hertz
    n_x, n_y = g.X.shape
    judged = (n_x, n_y) == (JUDGED_N_X, JUDGED_N_Y)
    density = "D-H" if case.compressible else "incompressible"
    book = literature.films(case.published, case=case.published_case, density=density)
    common = {"case": "v303", "system": case.name, "n_x": n_x, "n_y": n_y, "dX": g.h / result.a_x,
              "converged": result.converged, "iterations": result.iterations, "err_load": result.err_load,
              "inlet_reach": result.inlet_reach, "set_rtol_pressure": result.settings["rtol_pressure"],
              "set_rtol_interference": result.settings["rtol_interference"],
              "set_max_it_pressure": result.settings["max_it_pressure"], "judged_grid": judged}

    def row(cid, quantity, measured, reference, tol, source):
        err = measured / reference - 1.0 if reference else measured
        verdict = ("PASS" if abs(err) <= tol else "MISS") if (judged and tol is not None) else "RECORD"
        return {**common, "id": cid, "quantity": quantity, "measured": measured, "reference": reference, "rel_err": err,
                "tol": math.nan if tol is None else tol, "verdict": verdict, "source": source}

    ok = result.converged and abs(result.err_load) <= LOAD_TOL
    rows = [{**common, "id": "C0", "quantity": "err_load", "measured": result.err_load, "reference": 0.0,
             "rel_err": result.err_load, "tol": LOAD_TOL, "source": "README section 6",
             "verdict": ("PASS" if ok else "MISS") if judged else "RECORD"}]
    src = f"VennerBos1994 Table 1 {density} (printed p. 156)"
    for cid, q, measured, tol in (("C1", "H_c", result.H_c, TOL_HC), ("C2", "H_m", result.H_m, TOL_HM)):
        rows.append(row(cid, q, measured, book[REFERENCE_N_X, q], tol,
                        f"{src}, level 12 (n_x {REFERENCE_N_X})"))
    P = result.p / hz.p0_Pa
    spread = float(np.abs(P - P.mean(axis=1, keepdims=True)).max())          # in units of p_h
    rows.append({**common, "id": "C3", "quantity": "p_nonuniformity", "measured": spread, "reference": 0.0, "rel_err": spread,
                 "tol": TOL_UNIFORM, "source": "README section 6 (a line does not vary along its axis)",
                 "verdict": ("PASS" if spread <= TOL_UNIFORM else "MISS") if judged else "RECORD"})
    ref_p_h = literature.printed(case.published, case=case.published_case, quantity="p_h")
    rows.append(row("I2", "p_h", hz.p0_Pa, ref_p_h, _PRINTED_P_H / ref_p_h, "VennerBos1994 printed p. 155"))
    for cid, q, measured in (("S1", "H_c", result.H_c), ("S2", "H_m", result.H_m)):
        if (n_x, q) in book:
            rows.append(row(cid, q, measured, book[n_x, q], None, f"{src}, level of the same dX (n_x {n_x})"))

    R_x, E_prime = result.R_x, 2.0 * hz.E_star_Pa
    U_mean = result.eta_ref * result.u_mean / (E_prime * R_x)
    to_H = lambda h: film_scalings(h_m=h, R_x_m=R_x, s_x_ref_m=result.a_x, U_mean=U_mean)["H_venner"]     # noqa: E731
    F1 = to_H(moes(M=case.M, L=case.L, line=True, compressible=case.compressible, p_h_Pa=hz.p0_Pa)["H_c"]
              * R_x * (2.0 * U_mean) ** 0.5)
    F2 = to_H(pan_hamrock(W=result.load_applied / result.grid.length_y_m / (E_prime * R_x), U=U_mean,
                          G=case.alpha * E_prime)["H_c"] * R_x)
    rows.append(row("F1", "H_c", result.H_c, F1, None, "r301 moes line (Canzi2010 Eqs 4-10, 11)"))
    rows.append(row("F2", "H_c", result.H_c, F2, None, "r301 pan_hamrock Eq. (20) (PanHamrock1989)"))
    return rows
