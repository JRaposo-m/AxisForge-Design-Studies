"""Comparator of v301: a solved circular EHL contact against the published films (README section 6).

The film is read in the Hertz scaling ``H = h R_x / a^2`` (Venner and Bos 1994 p. 161; Venner and Lubrecht 2000), the
central film at the node ``X = Y = 0`` and the minimum film, and compared with the value the book prints for the same
spacing ``dX`` (``n_x`` of ``literature``). Judged only on the judged grid (``JUDGED_N_X``) of a judged case
(Venner and Lubrecht 2000); everything else is RECORD, as a MISS stays a MISS and a RECORD is never a pass.
"""
from __future__ import annotations

import math

from studies.references.r_analytical.r300_lubrication.r301_ehl_film_and_rheology import (
    dowson_higginson_density, film_scalings, hamrock_dowson, moes, nijenbanning)

from . import literature
from .construction import CircularCase

__all__ = ["check", "TOL_FILM", "LOAD_TOL", "JUDGED_N_X"]

TOL_FILM = 0.01       # [-] H_c and H_m vs the book at the same dX: V2 (the upper bound of the book's own grid convergence)
LOAD_TOL = 1e-5       # [-] |sum p h^2 / load - 1| of the precondition C0
JUDGED_N_X = 129      # [-] nodes along the rolling axis of the judged grid (LD-3): dX = 6/128 or 4/128 half-widths
_PRINTED_ALPHA_BAR = 0.005   # [-] half unit of the printed alpha_bar (two decimals)
_PRINTED_P_H = 5e6           # [Pa] half unit of the printed p_h (two significant digits, 1e7 Pa)


def _fit_H(result, H_moes: float) -> float:
    """A Moes-scaled film ``(h/R_x) U_sum^(-1/2)`` in the Hertz scaling ``h R_x / a^2`` of this result."""
    R_x = result.R_x
    U_mean = result.eta_ref * result.u_mean / (2.0 * result.hertz.E_star_Pa * R_x)
    h = H_moes * R_x * (2.0 * U_mean) ** 0.5
    return film_scalings(h_m=h, R_x_m=R_x, s_x_ref_m=result.a_x, U_mean=U_mean)["H_venner"]


def check(result, case: CircularCase) -> list[dict]:
    """Comparison records of one solved circular EHL contact against the published rows of ``case``.

    * C0 converged and ``|load error| <= 1e-5`` (precondition);
    * C1 ``H_c`` and C2 ``H_m`` within 1 % of the book at the same ``dX``;
    * I1 ``alpha_bar = alpha p_h`` and I2 ``p_h`` against the printed inputs (the construction is the case);
    * F1 Moes (circular, with the Dowson-Higginson correction when compressible) and F2 Nijenbanning (``D = 1``) central
      film, RECORD: the measured scatter of the fits against SlipPY;
    * F3 ``H_c`` and F4 ``H_m`` against Hamrock-Dowson 1977 Eqs (33), (28) at ``k = 1`` (``U`` with the mean speed, ``W = F/(E' R_x^2)``,
      ``G = alpha E'``; the fit is of compressible Roelands numerics, so no density correction), RECORD;
    * T1 ``H_c / H_m`` against the text of Venner and Bos (VB cases only), RECORD.

    Judged for a judged case at ``n_x = JUDGED_N_X``; otherwise RECORD. A row of a published grid the result does not
    have is not produced.

    Raises
    ------
    ValueError
        If ``result`` is not a point contact solve.
    """
    if result.contact.geometry.line:
        raise ValueError("v301.check takes a point contact; a line is v303")
    g, hz = result.grid, result.hertz
    n_x = g.X.shape[0]
    judged = case.judged and n_x == JUDGED_N_X
    book = literature.films(case.published, case=case.published_case, density="D-H" if case.compressible else "incompressible")
    common = {"case": "v301", "system": case.name, "n_x": n_x, "n_y": g.X.shape[1], "dX": g.h / result.a_x,
              "converged": result.converged, "iterations": result.iterations, "err_load": result.err_load,
              "inlet_reach": result.inlet_reach, "set_rtol_pressure": result.settings["rtol_pressure"],
              "set_rtol_interference": result.settings["rtol_interference"],
              "set_max_it_pressure": result.settings["max_it_pressure"], "judged_grid": judged}

    def row(cid, quantity, measured, reference, tol, source):
        err = measured / reference - 1.0 if reference else measured
        verdict = ("PASS" if abs(err) <= tol else "MISS") if (judged and tol is not None) else "RECORD"
        return {**common, "id": cid, "quantity": quantity, "measured": measured, "reference": reference, "rel_err": err,
                "tol": math.nan if tol is None else tol, "verdict": verdict, "source": source}

    rows = []
    ok = result.converged and abs(result.err_load) <= LOAD_TOL
    rows.append({**common, "id": "C0", "quantity": "err_load", "measured": result.err_load, "reference": 0.0,
                 "rel_err": result.err_load, "tol": LOAD_TOL, "source": "README section 6",
                 "verdict": ("PASS" if ok else "MISS") if judged else "RECORD"})
    src = f"{case.published} {case.published_case} (printed p. {'205-214' if case.judged else '160'})"
    for cid, q, measured in (("C1", "H_c", result.H_c), ("C2", "H_m", result.H_m)):
        if (n_x, q) in book:
            rows.append(row(cid, q, measured, book[n_x, q], TOL_FILM, src))
    # the other published grids of the same dX family are the next grids of v304; here the finest published value too
    finest = max(n for n, q in book if q == "H_c")
    for q, measured in (("H_c", result.H_c), ("H_m", result.H_m)):
        if n_x != finest and (finest, q) in book:
            rows.append(row("C1f" if q == "H_c" else "C2f", q, measured, book[finest, q], None,
                            f"{src}, finest grid n_x {finest}"))

    p_h = hz.p0_Pa
    if case.judged:
        for cid, q, measured, half in (("I1", "alpha_bar", case.alpha * p_h, _PRINTED_ALPHA_BAR),
                                       ("I2", "p_h", p_h, _PRINTED_P_H)):
            ref = literature.printed(case.published, case=case.published_case, quantity=q)
            rows.append(row(cid, q, measured, ref, half / ref, f"{case.published} Tables 6.2-6.3 (printed p. 195)"))
    else:
        ref = literature.printed(case.published, case=case.published_case, quantity="H_c/H_m")
        if case.compressible:
            rows.append(row("T1", "H_c/H_m", result.H_c / result.H_m, ref, None, "VennerBos1994 text, printed p. 159"))
    rho = dowson_higginson_density(p_h) if case.compressible else 1.0           # Canzi 2010 Eq. (11): the fits are incompressible
    F1 = _fit_H(result, moes(M=case.M, L=case.L, line=False, compressible=case.compressible, p_h_Pa=p_h)["H_c"])
    F2 = _fit_H(result, nijenbanning(M=case.M, L=case.L, D=1.0)["H_cen"]) / rho
    rows.append(row("F1", "H_c", result.H_c, F1, None, "r301 moes (Canzi2010 Eqs 15-18, 11)"))
    rows.append(row("F2", "H_c", result.H_c, F2, None, "r301 nijenbanning D = 1 (Nijenbanning1994 Eq. 9), density as Eq. (11)"))
    E_prime = 2.0 * hz.E_star_Pa
    U_mean = result.eta_ref * result.u_mean / (E_prime * result.R_x)
    hd = hamrock_dowson(U=U_mean, G=case.alpha * E_prime, W=result.load_applied / (E_prime * result.R_x**2), k=1.0)
    to_moes = (2.0 * U_mean) ** -0.5                                  # h/R_x -> the Moes scaling _fit_H takes
    rows.append(row("F3", "H_c", result.H_c, _fit_H(result, hd["H_c"] * to_moes), None,
                    "r301 hamrock_dowson k = 1 (HamrockDowson1977 Eq. 33, +-10 %)"))
    rows.append(row("F4", "H_m", result.H_m, _fit_H(result, hd["H_min"] * to_moes), None,
                    "r301 hamrock_dowson k = 1 (HamrockDowson1977 Eq. 28, +-5 %)"))
    return rows
