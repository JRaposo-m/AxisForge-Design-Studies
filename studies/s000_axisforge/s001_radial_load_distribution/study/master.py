"""Harris's side of s001, shared by the families: r03 judge, the master curve of derivation D2, criteria C0-C6.

r03 judges every ball run at the SAME azimuths, stiffness, clearance and load (Harris 2007 vol. 1 Eqs 7.16-7.17)
and gives the continuous curve ``J_r(eps)`` (Eq. 7.20) and Stribeck's constant (Eqs 7.23, 7.25,
``stribeck_constant``). The stiffness that C1 and C3 share with AxisForge is judged apart by C6 (AxisForge ``cp``
against exact Hertz, r02). Roller runs are judged with the roller's own law (:func:`roller_law`, the AxisForge
lamina model with the ISO profile) given to r03 as a callable, element by element.
Units: AxisForge mm, N, rad; r03 SI (m, N).
"""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy.optimize import brentq

from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import ISO16281RollerSolver

from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.r00_analytical_references.r03_load_zone import (DELTA_P_OVER_DWE, phi_roller, ring_load_distribution,
                                                              ring_roller, sjovall_integrals, solve_ring_displacement,
                                                              stribeck_constant)

from ._base import Family

# README section 6
BALANCE_RTOL = 1e-6   # |residual| <= 1e-6 F_r (ISO Eq. (16)); AxisForge's ``ok`` is recorded, not trusted (R-1021)
TOL_C0 = 1e-9         # ball azimuths [rad]: first on the load line, spacing 2 pi / Z
TOL_C1 = 1e-4         # max |Q_j(AxisForge) - Q_j(r03 discrete)| / Q_max
TOL_C3 = 1e-4         # |J_r(AxisForge) / J_r(r03 discrete at the run's eps) - 1|
TOL_C5 = 1e-6         # |delta_a + A sin(alpha_0)| [mm]: ring axially centred under F_a = 0 (derivation D1, step 1)
TOL_C6 = 2e-3         # |cp(AxisForge, ISO/TS 16281 Eq. (11)) / cp(exact Hertz, r02) - 1|, per geometry
TOL_C7A = 1e-10       # |Q(AxisForge) / Q(independent lamina sum of ISO Eqs (36), (37), (41), (42)) - 1|, one roller
# C7: |Q(AxisForge) / (c_L delta_p^(10/9) Phi(u)) - 1| <= min(0.15, 0.8 / max(u, 1)) / n_s on C7_U (review of D5,
# section 4: first-order midpoint error of the logarithmic ends, (10/9) ln 2 / (n_s u), and the oscillating edge,
# n_s |e| <= 0.126; worst |e| / bound 0.97 over n_s 30-200). Below u = 0.3 only recorded.
C7_U = tuple(float(u) for u in np.geomspace(0.3, 20.0, 60))
TOL_C10 = 1e-12       # |C_study / C_axisforge - b_m|, rollers (alpha_0 = 0, AxisForge prints C without b_m)
TOLERANCES = {"BALANCE_RTOL": BALANCE_RTOL, "C0": TOL_C0, "C1": TOL_C1, "C3": TOL_C3, "C5": TOL_C5, "C6": TOL_C6,
              "C7a": TOL_C7A, "C7": "min(0.15, 0.8/max(u,1))/n_s, u 0.3-20", "C10": TOL_C10}


# ------------------------------------------------------------------------------------------- judge (r03, r02)
def _k_n_si(bearing) -> float:
    """ISO ``cp`` [N/mm^1.5] as r03's ``K_n`` [N/m^1.5]: ``Q = cp delta_mm^1.5 = cp (1e3 delta_m)^1.5``."""
    return float(bearing.cp) * 1e3 ** 1.5


def roller_law(bearing):
    """The load-deflection law of ONE roller of the AxisForge lamina model, ``Q(delta)`` [N] of the approach
    ``delta`` [m] (r03 SI), as r03's ``law``.

    AxisForge's own ``ISO16281RollerSolver.elements`` (ISO/TS 16281 Eqs (36), (38)-(41), the ISO profile of
    Eqs (42)-(44), ``psi = 0``) at the ring displacement ``delta_r = delta + s/2``: the load of the roller on the load
    line, ``Q = sum_k c_s max(delta - 2 P(x_k), 0)^(10/9)``. Not a power law (the crowned laminae engage one after
    the other): :func:`n_eff` gives its local exponent.
    """
    j0 = int(np.argmin(np.abs(np.mod(np.asarray(bearing.phi_j) + np.pi, 2.0 * np.pi) - np.pi)))
    s = float(bearing.s)

    def law(delta_m):
        d = np.atleast_1d(np.asarray(delta_m, dtype=float))
        return np.array([float(np.sum(ISO16281RollerSolver.elements(bearing, 1e3 * x + 0.5 * s, 0.0)[3][j0]))
                         for x in d.ravel()]).reshape(d.shape)
    return law


def roller_lamina_sum(Dwe: float, Lwe: float, n_s: int, delta_mm: float) -> float:
    """Load [N] of one roller with the approach ``delta_mm`` [mm], written from ISO/TS 16281 alone (criterion C7a).

    Independent of AxisForge (its ``cs``, ``x_k``, ``P_xk`` are not read): ``n_s`` laminae of width ``L_we / n_s``
    centred at ``x_k = (L_we / n_s)(k + 1/2) - L_we / 2``; ``P(x) = 0.00035 D_we ln(1 / (1 - (2x / L_we)^2))``
    (Eq. (42), ``L_we <= 2.5 D_we`` only); ``q_k = (c_L / n_s) max(delta - 2 P(x_k), 0)^(10/9)``,
    ``c_L = 35 948 L_we^(8/9)`` (Eqs (35)-(37), (41) with ``psi = 0``). New: the judge of AxisForge's law cannot be
    AxisForge's own ``elements`` (that is ``roller_law``).
    """
    if Lwe > 2.5 * Dwe:
        raise ValueError(f"L_we {Lwe} > 2.5 D_we {Dwe}: Eqs (43)-(44), not covered by s001")
    x = (Lwe / n_s) * (np.arange(n_s) + 0.5) - 0.5 * Lwe
    P = 0.00035 * Dwe * np.log(1.0 / (1.0 - (2.0 * x / Lwe) ** 2))
    return float(35948.0 * Lwe ** (8.0 / 9.0) / n_s * np.sum(np.clip(delta_mm - 2.0 * P, 0.0, None) ** (10.0 / 9.0)))


def roller_groups(bearing, Fr_N: float) -> dict:
    """The groups of the roller ring (derivation D5): ``delta_p_mm = 0.0007 D_we``, ``s_hat_p = s / (2 delta_p)``,
    ``F_hat = F_r / (Z c_L delta_p^(10/9))`` (``c_L`` of AxisForge, ISO Eq. (35)). Units mm, N."""
    dp = DELTA_P_OVER_DWE * float(bearing.Dwe)
    return {"delta_p_mm": dp, "s_hat_p": 0.5 * float(bearing.s) / dp,
            "F_hat": Fr_N / (int(bearing.Z) * float(bearing.cL) * dp ** (10.0 / 9.0))}


_LAW_CHECKS: dict[tuple, dict] = {}


def law_check(bearing) -> dict:
    """C7a and C7 of one roller geometry (cached on ``(D_we, L_we, n_s)``) on the approaches ``u`` of ``C7_U``.

    ``C7a_rel``: max ``|Q_AF / Q_sum - 1|`` (``roller_law`` against :func:`roller_lamina_sum`); ``C7_e_max``: max
    ``|e|``, ``e = Q_AF / (c_L delta_p^(10/9) Phi(u)) - 1`` (r03 ``phi_roller``); ``C7_ratio``: max ``|e| / bound``,
    ``bound = min(0.15, 0.8 / max(u, 1)) / n_s``; ``C7_u_worst``, ``C7_e_worst`` the ``u`` and ``|e|`` of that maximum,
    ``C7_u_emax`` the ``u`` of the largest ``|e|``.
    """
    key = (float(bearing.Dwe), float(bearing.Lwe), int(bearing.n_s))
    if key not in _LAW_CHECKS:
        Dwe, Lwe, n_s = key
        dp, cL = DELTA_P_OVER_DWE * Dwe, float(bearing.cL)
        u = np.array(C7_U)
        q_af = roller_law(bearing)(1e-3 * dp * u)
        q_sum = np.array([roller_lamina_sum(Dwe, Lwe, n_s, dp * x) for x in u])
        e = q_af / (cL * dp ** (10.0 / 9.0) * phi_roller(u)) - 1.0
        ratio = np.abs(e) / (np.minimum(0.15, 0.8 / np.maximum(u, 1.0)) / n_s)
        i, j = int(np.argmax(ratio)), int(np.argmax(np.abs(e)))
        _LAW_CHECKS[key] = {"C7a_rel": float(np.max(np.abs(q_af / q_sum - 1.0))),
                            "C7_e_max": float(abs(e[j])), "C7_u_emax": float(u[j]), "C7_ratio": float(ratio[i]),
                            "C7_e_worst": float(abs(e[i])), "C7_u_worst": float(u[i]), "roller_law": f"{Dwe:g}/{Lwe:g}/{n_s}"}
    return _LAW_CHECKS[key]


def n_eff(law, delta_m: float, h: float = 1e-4) -> float:
    """Local exponent ``d ln Q / d ln delta`` of an element law at ``delta_m`` (central difference in ``ln delta``).

    On the AxisForge lamina law it returns the rippled exponent of the finite ``n_s`` (review of D5, N-4: up to 0.05
    around the continuous one): recorded only; the continuous ``n_eff(u)`` is r03 ``n_eff_roller``."""
    lo, hi = law(np.array([delta_m * (1.0 - h), delta_m * (1.0 + h)]))
    return float(math.log(hi / lo) / math.log((1.0 + h) / (1.0 - h)))


@functools.lru_cache(maxsize=None)
def cp_hertz(Dw: float, gamma: float, ri: float, re: float, E_MPa: float, nu: float) -> float:
    """Ball-raceway stiffness ``cp`` [N/mm^1.5] by exact Hertz (r02 ``hertz``, SlipPY ``hertz_full``; Johnson 1985
    Sec. 4.2): the ball on each raceway, approaches in series, ``cp = Q / (delta_i + delta_e)^1.5`` (ISO Eq. (10)).

    Same geometry as AxisForge's ``cp`` at ``gamma`` (AxisForge's ``D_w cos(alpha_0) / D_pw``): rolling-direction
    raceway radii ``D_w (1 - gamma) / (2 gamma)`` (inner, convex) and ``-D_w (1 + gamma) / (2 gamma)`` (outer,
    concave), groove radii ``-ri``, ``-re`` (concave); ``Dw, ri, re`` [mm], ``E_MPa`` [MPa]. ``cp`` does not
    depend on the load (``Q`` = 1 N is used).
    """
    Q, r_ball = 1.0, 0.5e-3 * Dw
    d = sum(hertz((r_ball, r_ball), (r_roll, -1e-3 * r_groove), 1e6 * E_MPa, nu, Q).delta_m
            for r_roll, r_groove in ((1e-3 * Dw * (1 - gamma) / (2 * gamma), ri),
                                     (-1e-3 * Dw * (1 + gamma) / (2 * gamma), re)))
    return Q / (1e3 * d) ** 1.5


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
    """r03 / r02 against one case: C0, C1, C3, C6 (balls), R1, R2 (balls) fields.

    Balls: r03 with ``K_n = cp``, ``n = 3/2``; C3 against the load-free discrete ``J_r(eps)``. Rollers: r03 with the
    roller's own law (:func:`roller_law`; ``K_n = cL``, ``n = 10/9`` only for the first bracket), C1 element by
    element and C3 ``|J_r(AxisForge) / J_r(r03, same F_r, s) - 1|`` (with a law that is not a power ``J_r`` depends on
    the load, not on ``eps`` only); ``n_eff`` at the most loaded roller; R1 against the power-law curve."""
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
    if family.kind == "roller":
        law = roller_law(bearing)
        ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=float(bearing.cL) * 1e3 ** n, n=n,
                                       clearance_m=1e-6 * case["s_um"], law=law)
        q_r03 = float(np.max(ring["Q_N"]))
        cont = ring_roller(case["s_hat_p"], case["F_hat"])
        out.update(r03_delta_r_um=1e6 * ring["delta_r_m"], C3_power_rel=out["C3_rel"],
                   C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                   C3_rel=abs(case["J_r"] / (case["Fr_N"] / (Z * q_r03)) - 1.0),
                   delta_max_um=1e6 * ring["delta_max_m"], n_eff_lamina=n_eff(law, ring["delta_max_m"]),
                   s_hat_p=case["s_hat_p"], F_hat=case["F_hat"], u_max=case["u_max"], n_eff=case["n_eff"],
                   St_AF=case["stribeck"], St_cont=cont["St"], epsilon_cont=cont["epsilon"],
                   N_zone=case["N_zone"], C9_St_rel=case["stribeck"] / cont["St"] - 1.0,
                   C10_C_ratio=1.0 / case["C_axisforge_over_declared"], **law_check(bearing))
    if family.kind == "ball":
        ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=_k_n_si(bearing), n=n,
                                       clearance_m=1e-6 * case["s_um"])
        e_cont = eps_master(case["s_hat"], n=n)
        cp_r02 = cp_hertz(float(bearing.Dw), float(bearing.gamma), float(bearing.ri), float(bearing.re),
                          float(bearing.e1), float(bearing.nu1))
        out.update(r03_delta_r_um=1e6 * ring["delta_r_m"],
                   C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                   s_hat=case["s_hat"], epsilon_master=e_cont, R2_eps_minus_master=eps - e_cont,
                   N_zone=case["N_zone"], cp_r02=cp_r02, C6_cp_rel=float(bearing.cp) / cp_r02 - 1.0)
    return out


def criteria(family: Family, level: str, cases: list[dict], judged: list[dict]) -> list[dict]:
    """S0, C0-C6, R1, R2 of README section 6 for the runs of one family and level.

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
    c1 = max(k["C1_dQ_over_Qmax"] for k in js)
    add("C1", "AxisForge = discrete Harris Eq. 7.17 (r03), element by element" + ("" if ball else
        ", with the roller's own law (lamina model, ISO profile)"), c1 <= TOL_C1, f"max |dQ|/Q_max = {c1:.2e}")
    nb = sum(c["balanced"] for c in solved)
    add("C2", "radial balance |residual| <= 1e-6 F_r", nb == len(solved),
        f"{nb}/{len(solved)}; AxisForge ok flag {sum(c['ok'] for c in solved)}/{len(solved)}")
    c3 = max(k["C3_rel"] for k in js)
    if ball:
        add("C3", "J_r depends on eps only: every F_r on the discrete curve J_r(eps)", c3 <= TOL_C3,
            f"max |J_r/J_r,disc - 1| = {c3:.2e}")
    else:
        add("C3", "J_r = r03 discrete J_r with the roller's own law at the same F_r and s", c3 <= TOL_C3,
            f"max |J_r/J_r,r03 - 1| = {c3:.2e} (power law 10/9 instead: "
            f"{max(k['C3_power_rel'] for k in js):.2e}, recorded)")
    zero = [c for c in solved if c["s_um"] == 0.0]
    if zero:
        e = max(abs(c["epsilon"] - 0.5) for c in zero)
        st = sorted({round(c["stribeck"], 4) for c in zero})
        st = st if len(st) <= 6 else f"{st[0]}-{st[-1]} ({len(st)} values)"
        add("C4", "s = 0: eps = 0.5; Z Q_max / F_r vs Stribeck (Harris Eq. 7.23 / 7.25)", e <= 1e-9,
            f"max |eps - 0.5| = {e:.1e}; Z Q_max/F_r = {st} vs {stribeck_constant(n=family.n):.4f} "
            "(continuous; the difference is " + ("the finite-Z effect A1 of derivation D1, at phase 0)" if ball
                                                 else "the ISO profile and the finite Z at phase 0, README sec. 6)"))
    if ball:
        c5 = max(c["C5_delta_a_err_mm"] for c in solved)
        add("C5", "ring axially centred under F_a = 0: delta_a = -A sin(alpha_0) (Eq. (12) -> Harris 7.10)",
            c5 <= TOL_C5, f"max |delta_a + A sin(alpha_0)| = {c5:.1e} mm")
        geo = {k["cp_r02"]: k["C6_cp_rel"] for k in js}          # one entry per geometry (D_w, gamma, r_i, r_e)
        c6 = [abs(v) for v in geo.values()]
        add("C6", "stiffness: AxisForge cp (ISO/TS 16281 Eq. (11)) = exact Hertz (r02), per geometry",
            max(c6) <= TOL_C6, f"max |cp/cp_r02 - 1| = {max(c6):.2e} over {len(geo)} geometries")
    if not ball:
        geo = {k["roller_law"]: (k["C7a_rel"], k["C7_ratio"]) for k in js}   # one entry per law (D_we/L_we/n_s)
        c7a, c7 = max(g[0] for g in geo.values()), max(g[1] for g in geo.values())
        add("C7a", "one roller: AxisForge Q = lamina sum written from ISO Eqs (35)-(37), (41), (42) alone",
            c7a <= TOL_C7A, f"max |Q/Q_sum - 1| = {c7a:.1e} over {len(geo)} roller laws (D_we, L_we, n_s), u 0.3-20")
        worst = max(js, key=lambda k: k["C7_ratio"])
        add("C7", "one roller: AxisForge Q = c_L delta_p^(10/9) Phi(u) within the midpoint bound "
            "min(0.15, 0.8/max(u,1))/n_s (u 0.3-20)", c7 <= 1.0,
            f"max |e|/bound = {c7:.2f} at u = {worst['C7_u_worst']:.2f} (|e| {worst['C7_e_worst']:.2e}); largest "
            f"|e| {worst['C7_e_max']:.2e} at u = {worst['C7_u_emax']:.2f}")
        c9 = [k["C9_St_rel"] for k in js]
        add("C9", "St(AxisForge, Z rollers, n_s laminae, phase 0) / St(continuous ring of D5 at s_hat_p, F_hat) - 1",
            None, f"from {min(c9):+.2%} to {max(c9):+.2%} (finite Z and n_s; judged in N2)")
        c10 = max(abs(k["C10_C_ratio"] - 1.1) for k in js)
        add("C10", "C_study / C_axisforge = b_m = 1.1 exactly (alpha_0 = 0; AxisForge C without b_m)",
            c10 <= TOL_C10, f"max |ratio - 1.1| = {c10:.1e}")
    r1 = [k["R1_rel_to_continuous"] for k in js]
    add("R1", "distance to the continuous curve Eq. 7.20 (finite Z at phase 0; rollers also the ISO profile)", None,
        f"J_r/J_r,cont - 1 from {min(r1):+.2%} to {max(r1):+.2%}")
    if ball:
        r2 = [k["R2_eps_minus_master"] for k in js]
        add("R2", "distance to the continuous master curve eps(s_hat) (derivation D2; finite Z at phase 0, as R1)",
            None, f"eps - eps_cont(s_hat) from {min(r2):+.4f} to {max(r2):+.4f}")
    return rows


def jr_line(n: float, label: str, eps_min: float = 0.01) -> list[dict]:
    """Records of the continuous curve ``J_r(eps)`` (Harris Eq. 7.20, r03) for ``plots.load_zone_sweep``."""
    return [{"epsilon": float(e), "quantity": "J_r", "y": sjovall_integrals(float(e), n=n)["J_r"], "series": label,
             "source": "r03"} for e in np.linspace(eps_min, 0.5, 100)]
