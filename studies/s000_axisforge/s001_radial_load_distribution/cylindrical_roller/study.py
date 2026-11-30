"""s001 for cylindrical roller bearings (NU, n = 10/9, ISO profile): ``CylindricalRollerStudy``.

The family always applies the ISO reference profile (ISO/TS 16281 Eq. (42), R5-BE3): the roller law is not a pure
delta^(10/9) (derivation D5: ``Q = c_L delta_p^(10/9) Phi(u)``). The judge uses the roller's own law
(:meth:`CylindricalRollerStudy.roller_law`, the AxisForge lamina model) given to r03 as a callable; N0 adds the law
table and ``St(s = 0)`` against ``k``, N1 the geometries against the catalogue, C8 (similarity), the continuous
surface and the A1 / A4 boundaries.

N2 as the deep groove N2, with the roller's own law instead of a power. Dimensionless (derivation D5): lengths over
``delta_p = 0.0007 D_we``, loads over ``c_L delta_p^(10/9)``, so the element law is ``Q = Phi(u)``, the clearance
``s = 2 s_hat_p`` and ``F_r = Z F_hat``; the result depends on ``F_hat`` too (``n2_F_hat``, the concept review
section 4).

- N2a (:meth:`~CylindricalRollerStudy.n2_phase_sweep`): ``psi_0`` in ``[0, pi/Z]`` for ``n2_Z_band``, the
  ``s_hat_p`` grid and ``n2_F_hat``: ``St`` with r03's 1-DOF ring and the 2-DOF ring (``N2.solve_2dof`` with
  ``law``); law: the continuous ``Phi`` (:meth:`~CylindricalRollerStudy.phi_fast`), so the deviation from the
  continuous ring is the finite ``Z`` alone.
- N2b (:meth:`~CylindricalRollerStudy.n2_band`): per ``(Z, F_hat, s_hat_p)`` the deviation ``J_r,disc / J_r,cont -
  1`` (1-DOF, as the ball N2b) over the phase against ``N_zone = Z psi_l / pi`` of the continuous ring (r03
  ``ring_roller``, phase-free); :meth:`~CylindricalRollerStudy.ball_band` the same procedure with the ball law
  ``u^(3/2)`` and :meth:`~CylindricalRollerStudy.compare_ball_band` the two at equal ``N_zone`` (the deep groove N2b
  band is at fixed ``eps`` on a ``psi_l`` grid, Z 6-30: below ``N_zone`` 4 it is not the same quantity, close
  review I-1).
- B1 (:meth:`~CylindricalRollerStudy.n2_axisforge_band`): every AxisForge N1 point (phase 0) against its own band,
  computed with the 40-lamina law (:meth:`~CylindricalRollerStudy.lamina_phi`, = AxisForge's law by C7a) at its
  ``(Z, s_hat_p, F_hat)``.
Units: AxisForge mm, N, rad; r03 SI (m, N).
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, CylindricalRollerFamily
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import ISO16281RollerSolver
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.validation import check_bearing_ready
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from studies.references.r_analytical.r000_axisforge.r002_load_zone import (DELTA_P_OVER_DWE, K_LIGHT_ROLLER, n_eff_roller,
                                                              phi_roller, ring_roller, solve_ring_displacement,
                                                              stribeck_constant)

from studies.outputs.l000_axisforge.plots import bearing_loads as plots

from .._base import FamilyStudy
from ..evaluation import TOL_C7A, TOL_C8, TOL_C10, criterion, eps_master
from ..outputs import jr_curve, jr_points_by_load, plot
from ..study_levels import N0, N1, N2
from .inputs import CylindricalRollerInputs

_A = 10.0 / 9.0
_U0 = 2.0 - 2.0 * math.log(2.0)   # heavy-load offset of Phi (review of D5, N-1)
# C7: |Q(AxisForge) / (c_L delta_p^(10/9) Phi(u)) - 1| <= min(0.15, 0.8 / max(u, 1)) / n_s on C7_U (review of D5,
# section 4: first-order midpoint error of the logarithmic ends, (10/9) ln 2 / (n_s u), and the oscillating edge,
# n_s |e| <= 0.126; worst |e| / bound 0.97 over n_s 30-200). Below u = 0.3 only recorded.
C7_U = tuple(float(u) for u in np.geomspace(0.3, 20.0, 60))
CONT = "continuous lamina model (D5)"
N_LIGHT, N_HEAVY = 29 / 18, 10 / 9   # figures


# module-level caches (a cache on a method would key on the study instance)
@functools.lru_cache(maxsize=1)
def _phi_table():
    u = np.geomspace(1e-7, 1e4, 1100)
    return PchipInterpolator(np.log(u), np.log(phi_roller(u)))


@functools.lru_cache(maxsize=1)
def _energy_table():
    u = np.geomspace(1e-7, 1e4, 20000)
    head = K_LIGHT_ROLLER * u[0] ** (47.0 / 18.0) / (47.0 / 18.0)       # int_0^u0 of the light-load limit
    return PchipInterpolator(np.log(u),
                             np.log(head + cumulative_trapezoid(CylindricalRollerStudy.phi_fast(u), u, initial=0.0)))


@functools.lru_cache(maxsize=None)
def _ring_roller(s_hat_p: float, F_hat: float) -> dict:
    return ring_roller(s_hat_p, F_hat)


class CylindricalRollerStudy(FamilyStudy):
    """s001 for cylindrical roller bearings (NU), ``CylindricalRollerInputs``.

    Ratings: C and C0 from ``study``, as the deep groove family. The roller law check (C7a, C7) is cached on the
    study per ``(D_we, L_we, n_s)`` (21 laws for the 3024 N1 cases).
    """
    name, kind, n = "cylindrical_roller", "roller", 10 / 9
    INPUTS = CylindricalRollerInputs
    LEVELS = (N0, N1, N2)
    QUESTIONS = {
        "N0": "Does the clearance sweep of one roller bearing follow Harris Eq. 7.22 with the roller's own "
              "load-deflection law, and is that law the continuous law Phi(u) of D5?",
        "N1": "Do the roller geometries of the family lie on the master surface eps(s_hat_p; F_hat) of D5, and where "
              "do the ratings stop applying?",
        "N2": "Where do the continuous ring of D5 (phase of the roller set, N_zone) and the rating approximation "
              "Eq. 7.24 stop holding for rollers?"}
    GEOMETRY_GRID = ("dwe_over_section", "gap_over_dwe")
    N2_COVERAGE = (("Z", "n2_Z_band"), ("s_hat_p", "n2_s_hat_p"), ("F_hat", "n2_F_hat"))   # R14
    ABBR = "cr"
    FIGURES = {"N0": {"F3": "jr_curve", "F11": "n_eff", "F12": "St_zero_k"},
               "N1": {"F13": "surface", "F14": "limits", "F15": "F_hat_k"},
               "N2": {"F16": "phase", "F17": "band", "F18": "st5"}}
    JR_N_ALT = 1.1
    C1_WHAT = ("AxisForge = discrete Harris Eq. 7.17 (r03), element by element, with the roller's own law (lamina "
               "model, ISO profile)")
    C3_WHAT = "J_r = r03 discrete J_r with the roller's own law at the same F_r and s"
    C3_DETAIL = "max |J_r/J_r,r03 - 1| = {c3:.2e} (power law 10/9 instead: {c3_power:.2e}, recorded)"
    C4_NOTE = "the ISO profile and the finite Z at phase 0, README sec. 6)"
    B1_WHAT = "AxisForge N1 points (phase 0, s > 0) = phase-0 member of their r03 band (40-lamina law)"
    B1_DETAIL = "{n} points; max outside {outside:.1e}, max phase-0 error {p0:.1e}"

    def __init__(self, inputs=None):
        super().__init__(inputs)
        self._law_checks: dict[tuple, dict] = {}

    # ------------------------------------------------------------------------------- one case
    def solve(self, bearing, Fr_N: float, *, tol: float | None = None):
        """``ISO16281RollerSolver.solve_contact`` (ISO/TS 16281 Eqs (38)-(45), laminae), initial guess 0
        (AxisForge's own), after the readiness check that ``solve()`` runs first (hook: the arguments differ from
        the ball call)."""
        check_bearing_ready(bearing, bearing.label, ISO16281RollerSolver.CAPABILITY)
        solver = ISO16281RollerSolver() if tol is None else ISO16281RollerSolver(tol=tol)
        return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, delta_r_init=0.0, psi=0.0, phi_Fr=0.0)

    def bearing(self, geometry: dict, s_mm: float) -> Bearing:
        """Cylindrical roller bearing of ``geometry`` (``Dw`` = D_we, ``Lwe``, ``Dpw``, ``Z``, ``n_s``) in its ISO 15
        envelope, unsolved. Raises when the rollers do not fit (``D_pw sin(pi/Z) <= D_we``) or ``L_we > 2.5 D_we``
        (ISO Eqs (43)-(44), out of scope)."""
        g = geometry
        if g["Dpw"] * math.sin(math.pi / g["Z"]) <= g["Dw"]:
            raise ValueError(f"{g['Z']} rollers of {g['Dw']} mm do not fit on the pitch circle {g['Dpw']} mm")
        if g["Lwe"] > 2.5 * g["Dw"]:
            raise ValueError(f"L_we {g['Lwe']} > 2.5 D_we {g['Dw']}: long roller, out of scope")
        d, D, B = self.envelopes[g["envelope"]]
        return Bearing.assemble(family=CylindricalRollerFamily(),
                                catalog=BearingCatalog(d=d, D=D, b=B, designation=f"{g['envelope']}-like",
                                                       arrangement="non-locating", label=g["label"]),
                                geometry=dict(Z=g["Z"], Dwe=g["Dw"], Lwe=g["Lwe"], Dpw=g["Dpw"], n_s=g["n_s"],
                                              s=s_mm, **self.steel))

    @staticmethod
    def roller_groups(bearing, Fr_N: float) -> dict:
        """The groups of the roller ring (derivation D5): ``delta_p_mm = 0.0007 D_we``, ``s_hat_p = s / (2 delta_p)``,
        ``F_hat = F_r / (Z c_L delta_p^(10/9))`` (``c_L`` of AxisForge, ISO Eq. (35)). Units mm, N."""
        dp = DELTA_P_OVER_DWE * float(bearing.Dwe)
        return {"delta_p_mm": dp, "s_hat_p": 0.5 * float(bearing.s) / dp,
                "F_hat": Fr_N / (int(bearing.Z) * float(bearing.cL) * dp ** (10.0 / 9.0))}

    def groups(self, bearing, result, Fr_N: float) -> dict:
        """Derivation D5: :meth:`roller_groups` and the state of the most loaded roller (on the load line at phase
        0): ``u_max = (delta_r - s/2) / delta_p``, its loaded length fraction ``lambda_c = sqrt(1 - e^-u)`` and the
        continuous exponent ``n_eff(u)`` (r03; the review keeps these as descriptors, not as a rule A5)."""
        g = self.roller_groups(bearing, Fr_N)
        u = (float(result.delta_r) - 0.5 * float(bearing.s)) / g["delta_p_mm"]
        return {**g, "Lwe_mm": float(bearing.Lwe), "n_s": int(bearing.n_s), "u_max": u,
                "lambda_c": math.sqrt(-math.expm1(-u)) if u > 0.0 else 0.0,
                "n_eff": n_eff_roller(u) if u > 0.0 else math.nan}

    # ------------------------------------------------------------------------------- the domain
    @staticmethod
    def z_rule(Dwe: float, Dpw: float, gap_over_dwe: float) -> int:
        """Largest roller count with the chord between neighbouring centres ``D_pw sin(pi / Z)`` at least
        ``(1 + gap) D_we`` (the rollers fit with the gap ``gap D_we`` between them)."""
        return int(math.floor(math.pi / math.asin((1.0 + gap_over_dwe) * Dwe / Dpw)))

    def geometry(self, envelope: str, fraction: float, gap_over_dwe: float) -> dict:
        """``D_we = round(fraction (D - d)/2, 3)``, ``L_we = round(lwe_over_B B, 3)``, ``Z`` of the gap, ``n_s`` of the
        inputs; every geometry has ``L_we <= 2.5 D_we`` (checked by :meth:`bearing`)."""
        d, D, B = self.envelopes[envelope]
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        Dw = round(fraction * section, 3)
        Z = self.z_rule(Dw, Dpw, gap_over_dwe)
        return {"envelope": envelope, "d": d, "Dw": Dw, "Lwe": round(self.inputs.lwe_over_B * B, 3), "Dpw": Dpw,
                "Z": Z, "n_s": self.inputs.n_s, "label": f"{envelope}_Dwe{Dw:g}_Z{Z}"}

    def clearances(self, geometry: dict) -> list[tuple[str, float]]:
        """``("zero", 0)`` and every group of the bore at both limits."""
        return [("zero", 0)] + super().clearances(geometry)

    def case_tags(self, level: str, geometry: dict, s_um: float, Fr_N: float, **extra) -> dict:
        g = geometry
        head = {"family": self.name, "level": level, "envelope": g["envelope"]}
        if level == "N0":                                   # the column order of the N0 records
            return {**head, "Z": g["Z"], "Dw_mm": g["Dw"], "Dpw_mm": g["Dpw"], "gamma": g["Dw"] / g["Dpw"],
                    "s_um": s_um, "Fr_N": Fr_N, **extra}
        tags = {**head, "Dw_mm": g["Dw"], "Lwe_mm": g["Lwe"], "Dpw_mm": g["Dpw"], "Z": g["Z"],
                "gamma": g["Dw"] / g["Dpw"], "s_um": s_um, "Fr_N": Fr_N,
                **{k: g[k] for k in self.GEOMETRY_GRID if k in g}, **extra}
        if level == "N1":
            cat_c, cat_c0 = self.catalogue[g["envelope"]]
            tags.update(C_catalogue_kN=cat_c, C0_catalogue_kN=cat_c0)
        return tags

    # ------------------------------------------------------------------------------- the roller law
    @staticmethod
    def roller_law(bearing):
        """The load-deflection law of ONE roller of the AxisForge lamina model, ``Q(delta)`` [N] of the approach
        ``delta`` [m] (r03 SI), as r03's ``law``.

        AxisForge's own ``ISO16281RollerSolver.elements`` (ISO/TS 16281 Eqs (36), (38)-(41), the ISO profile of
        Eqs (42)-(44), ``psi = 0``) at the ring displacement ``delta_r = delta + s/2``: the load of the roller on
        the load line, ``Q = sum_k c_s max(delta - 2 P(x_k), 0)^(10/9)``. Not a power law (the crowned laminae
        engage one after the other): :meth:`n_eff_lamina` gives its local exponent.
        """
        j0 = int(np.argmin(np.abs(np.mod(np.asarray(bearing.phi_j) + np.pi, 2.0 * np.pi) - np.pi)))
        s = float(bearing.s)

        def law(delta_m):
            d = np.atleast_1d(np.asarray(delta_m, dtype=float))
            return np.array([float(np.sum(ISO16281RollerSolver.elements(bearing, 1e3 * x + 0.5 * s, 0.0)[3][j0]))
                             for x in d.ravel()]).reshape(d.shape)
        return law

    @staticmethod
    def roller_lamina_sum(Dwe: float, Lwe: float, n_s: int, delta_mm: float) -> float:
        """Load [N] of one roller with the approach ``delta_mm`` [mm], written from ISO/TS 16281 alone (criterion
        C7a).

        Independent of AxisForge (its ``cs``, ``x_k``, ``P_xk`` are not read): ``n_s`` laminae of width
        ``L_we / n_s`` centred at ``x_k = (L_we / n_s)(k + 1/2) - L_we / 2``;
        ``P(x) = 0.00035 D_we ln(1 / (1 - (2x / L_we)^2))`` (Eq. (42), ``L_we <= 2.5 D_we`` only);
        ``q_k = (c_L / n_s) max(delta - 2 P(x_k), 0)^(10/9)``, ``c_L = 35 948 L_we^(8/9)`` (Eqs (35)-(37), (41) with
        ``psi = 0``). With ``delta_p = 2 x 0.00035 D_we`` and ``xi_k = 2 x_k / L_we`` the sum is
        ``c_L delta_p^(10/9) mean_k max(u - g(xi_k), 0)^(10/9)``, ``u = delta / delta_p``: the lamina sum of
        :meth:`lamina_phi`, written once (José's decision 13); the ISO constants stay literal here, so C7a still
        checks AxisForge's constant and exponent (review finding 6). The judge of AxisForge's law cannot be
        AxisForge's own ``elements`` (that is :meth:`roller_law`).
        """
        if Lwe > 2.5 * Dwe:
            raise ValueError(f"L_we {Lwe} > 2.5 D_we {Dwe}: Eqs (43)-(44), not covered by s001")
        dp = 2.0 * 0.00035 * Dwe                       # Eq. (42): P(x) = 0.00035 D_we g(2x / L_we)
        return float(35948.0 * Lwe ** (8.0 / 9.0) * dp ** (10.0 / 9.0)
                     * CylindricalRollerStudy.lamina_phi(delta_mm / dp, n_s))

    def law_check(self, bearing) -> dict:
        """C7a and C7 of one roller geometry (cached on ``(D_we, L_we, n_s)``) on the approaches ``u`` of ``C7_U``.

        ``C7a_rel``: max ``|Q_AF / Q_sum - 1|`` (:meth:`roller_law` against :meth:`roller_lamina_sum`);
        ``C7_e_max``: max ``|e|``, ``e = Q_AF / (c_L delta_p^(10/9) Phi(u)) - 1`` (r03 ``phi_roller``);
        ``C7_ratio``: max ``|e| / bound``, ``bound = min(0.15, 0.8 / max(u, 1)) / n_s``; ``C7_u_worst``,
        ``C7_e_worst`` the ``u`` and ``|e|`` of that maximum, ``C7_u_emax`` the ``u`` of the largest ``|e|``.
        """
        key = (float(bearing.Dwe), float(bearing.Lwe), int(bearing.n_s))
        if key not in self._law_checks:
            Dwe, Lwe, n_s = key
            dp, cL = DELTA_P_OVER_DWE * Dwe, float(bearing.cL)
            u = np.array(C7_U)
            q_af = self.roller_law(bearing)(1e-3 * dp * u)
            q_sum = np.array([self.roller_lamina_sum(Dwe, Lwe, n_s, dp * x) for x in u])
            e = q_af / (cL * dp ** (10.0 / 9.0) * phi_roller(u)) - 1.0
            ratio = np.abs(e) / (np.minimum(0.15, 0.8 / np.maximum(u, 1.0)) / n_s)
            i, j = int(np.argmax(ratio)), int(np.argmax(np.abs(e)))
            self._law_checks[key] = {"C7a_rel": float(np.max(np.abs(q_af / q_sum - 1.0))),
                                     "C7_e_max": float(abs(e[j])), "C7_u_emax": float(u[j]),
                                     "C7_ratio": float(ratio[i]), "C7_e_worst": float(abs(e[i])),
                                     "C7_u_worst": float(u[i]), "roller_law": f"{Dwe:g}/{Lwe:g}/{n_s}"}
        return self._law_checks[key]

    @staticmethod
    def n_eff_lamina(law, delta_m: float, h: float = 1e-4) -> float:
        """Local exponent ``d ln Q / d ln delta`` of an element law at ``delta_m`` (central difference in
        ``ln delta``). On the AxisForge lamina law it returns the rippled exponent of the finite ``n_s`` (review of
        D5, N-4: up to 0.05 around the continuous one): recorded only; the continuous ``n_eff(u)`` is r03
        ``n_eff_roller``."""
        lo, hi = law(np.array([delta_m * (1.0 - h), delta_m * (1.0 + h)]))
        return float(math.log(hi / lo) / math.log((1.0 + h) / (1.0 - h)))

    @staticmethod
    def phi_fast(u):
        """``Phi(u)`` of r03 ``phi_roller`` through a monotone cubic in ``ln u`` (1100 nodes, ``1e-7 <= u <= 1e4``;
        within 1e-7 of ``phi_roller``, tested), ``K_LIGHT_ROLLER u^(29/18)`` below and ``(u - u_0)^(10/9)`` above;
        0 for ``u <= 0``. Needed because the ring solves call the law many thousand times."""
        u = np.asarray(u, dtype=float)
        out = np.zeros_like(u)
        lo, hi = (u > 0.0) & (u < 1e-7), u > 1e4
        mid = (u >= 1e-7) & ~hi
        out[lo] = K_LIGHT_ROLLER * u[lo] ** (29.0 / 18.0)
        out[mid] = np.exp(_phi_table()(np.log(u[mid])))
        out[hi] = (u[hi] - _U0) ** _A
        return out

    @staticmethod
    def energy_fast(u):
        """Elastic energy of one roller, ``Psi(u) = int_0^u Phi`` (units of D5), for the potential of the 2-DOF ring
        (``N2.solve_2dof``, ``energy=``): trapezoid on 20 000 nodes in ``ln u`` of :meth:`phi_fast`, monotone cubic
        in ``ln u``; ``(u - u_0)^(19/9) / (19/9)`` continued above 1e4. Only the minimiser uses it."""
        u = np.asarray(u, dtype=float)
        out = np.zeros_like(u)
        mid = (u > 0.0) & (u <= 1e4)
        out[mid] = np.exp(_energy_table()(np.log(np.clip(u[mid], 1e-7, None))))
        hi = u > 1e4
        out[hi] = (np.exp(_energy_table()(np.log(1e4)))
                   + ((u[hi] - _U0) ** (19 / 9) - (1e4 - _U0) ** (19 / 9)) / (19 / 9))
        return out

    @staticmethod
    def lamina_phi(u, n_s: int = 40):
        """The ISO lamina law in the units of D5: ``Q / (c_L delta_p^(10/9)) = mean_k max(u - g(xi_k), 0)^(10/9)``,
        ``xi_k`` the ``n_s`` lamina midpoints on (-1, 1), ``g = -ln(1 - xi^2)`` (Eqs (36), (37), (41), (42));
        AxisForge's law of one roller divided by ``c_L delta_p^(10/9)`` (C7a), vectorised."""
        xi = -1.0 + (np.arange(n_s) + 0.5) * 2.0 / n_s
        g = -np.log1p(-xi * xi)
        u = np.asarray(u, dtype=float)
        return np.mean(np.clip(u[..., None] - g, 0.0, None) ** _A, axis=-1)

    # ------------------------------------------------------------------------------- judge
    def judge_case(self, bearing, case: dict, Q, phi, common: dict) -> dict:
        """r03 with the roller's own law (:meth:`roller_law`; ``K_n = cL``, ``n = 10/9`` only for the first
        bracket): C1 element by element, C3 ``|J_r(AxisForge) / J_r(r03, same F_r, s) - 1|`` (with a law that is
        not a power ``J_r`` depends on the load, not on ``eps`` only; the power-law C3 is kept as
        ``C3_power_rel``), ``n_eff`` at the most loaded roller, C9 against the continuous ring of D5, C10, C7a /
        C7 (:meth:`law_check`)."""
        n, Z = self.n, len(phi)
        law = self.roller_law(bearing)
        ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=float(bearing.cL) * 1e3 ** n, n=n,
                                       clearance_m=1e-6 * case["s_um"], law=law)
        q_r03 = float(np.max(ring["Q_N"]))
        cont = ring_roller(case["s_hat_p"], case["F_hat"])
        return dict(r03_delta_r_um=1e6 * ring["delta_r_m"], C3_power_rel=common["C3_rel"],
                    C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                    C3_rel=abs(case["J_r"] / (case["Fr_N"] / (Z * q_r03)) - 1.0),
                    delta_max_um=1e6 * ring["delta_max_m"], n_eff_lamina=self.n_eff_lamina(law, ring["delta_max_m"]),
                    s_hat_p=case["s_hat_p"], F_hat=case["F_hat"], u_max=case["u_max"], n_eff=case["n_eff"],
                    St_AF=case["stribeck"], St_cont=cont["St"], epsilon_cont=cont["epsilon"],
                    N_zone=case["N_zone"], C9_St_rel=case["stribeck"] / cont["St"] - 1.0,
                    C10_C_ratio=1.0 / case["C_axisforge_over_declared"], **self.law_check(bearing))

    def family_criteria(self, level: str, js: list[dict], solved: list[dict]) -> tuple[list, list]:
        """C7a, C7 (one roller law), C9 (St against the continuous ring, recorded), C10 (b_m) before R1."""
        geo = {k["roller_law"]: (k["C7a_rel"], k["C7_ratio"]) for k in js}   # one entry per law (D_we/L_we/n_s)
        c7a, c7 = max(g[0] for g in geo.values()), max(g[1] for g in geo.values())
        worst = max(js, key=lambda k: k["C7_ratio"])
        c9 = [k["C9_St_rel"] for k in js]
        c10 = max(abs(k["C10_C_ratio"] - 1.0) for k in js)
        return ([criterion(self, level, "C7a", "one roller: AxisForge Q = lamina sum written from ISO Eqs (35)-(37), "
                           "(41), (42) alone", c7a <= TOL_C7A,
                           f"max |Q/Q_sum - 1| = {c7a:.1e} over {len(geo)} roller laws (D_we, L_we, n_s), u 0.3-20"),
                 criterion(self, level, "C7", "one roller: AxisForge Q = c_L delta_p^(10/9) Phi(u) within the "
                           "midpoint bound min(0.15, 0.8/max(u,1))/n_s (u 0.3-20)", c7 <= 1.0,
                           f"max |e|/bound = {c7:.2f} at u = {worst['C7_u_worst']:.2f} (|e| {worst['C7_e_worst']:.2e}); "
                           f"largest |e| {worst['C7_e_max']:.2e} at u = {worst['C7_u_emax']:.2f}"),
                 criterion(self, level, "C9", "St(AxisForge, Z rollers, n_s laminae, phase 0) / St(continuous ring of "
                           "D5 at s_hat_p, F_hat) - 1", None,
                           f"from {min(c9):+.2%} to {max(c9):+.2%} (finite Z and n_s; judged in N2)"),
                 criterion(self, level, "C10", "C_study / C_axisforge = 1 exactly (alpha_0 = 0; both with b_m = 1.1, "
                           "AxisForge a04284e)", c10 <= TOL_C10, f"max |ratio - 1| = {c10:.1e}")], [])

    def figures(self, level: str, run, fig_dir: Path) -> list[Path]:
        """F3, F11, F12 (N0), F13-F15 (N1), F16-F18 (N2): records in, PNG out through ``studies/outputs``; F3 with
        the shared builder ``outputs.jr_curve``. Every AxisForge point is at phase 0 (a roller on the load line)."""
        return {"N0": _figures_n0, "N1": _figures_n1, "N2": _figures_n2}[level](self, level, run, Path(fig_dir))

    # ------------------------------------------------------------------------------- N0 and N1 analyses
    def analyses(self, level: str, run) -> tuple[dict, list]:
        return {"N0": self.n0_analyses, "N1": self.n1_analyses}.get(level, lambda r: ({}, []))(run)

    def st_zero_k(self, b) -> list[dict]:
        """``St = Z Q_max / F_r`` at zero clearance against ``k = F_r / C0`` (``n0_st_k``; C0 Harris Eq. 9.9) for the
        bearing ``b`` (``s = 0``): AxisForge (phase 0, ``solve_contact`` with ``st_zero_k_tol``), r03 with
        AxisForge's roller law at the phase ``pi / Z`` (the other symmetric phase, where the 1-DOF ring is exact;
        review N-5) and the continuous ring of D5 (``ring_roller(0, F_hat)``). Fields ``k``, ``Fr_N``, ``F_hat``,
        ``u_max``, ``St_AF``, ``St_phase_half``, ``St_cont``."""
        C0, Z, law = self.ratings.c0_study(b), int(b.Z), self.roller_law(b)
        psi = np.asarray(b.phi_j) + math.pi / Z
        out = []
        for k in self.inputs.n0_st_k:
            Fr = k * C0
            res = self.solve(b, Fr, tol=self.inputs.st_zero_k_tol)
            half = solve_ring_displacement(Fr, psi_rad=psi, K_n=float(b.cL) * 1e3 ** (10 / 9), n=10 / 9, law=law)
            g = self.roller_groups(b, Fr)
            cont = ring_roller(0.0, g["F_hat"])
            out.append({"k": float(k), "Fr_N": Fr, "F_hat": g["F_hat"], "u_max": cont["u_max"],
                        "St_AF": Z * float(np.max(res.row.Q_j)) / Fr,
                        "St_phase_half": Z * float(np.max(half["Q_N"])) / Fr, "St_cont": cont["St"]})
        return out

    def n0_analyses(self, run) -> tuple[dict, list]:
        """N0 tables beside the cases and their criteria rows.

        ``s001_N0_roller_law``: ``Q(delta)`` of one roller (AxisForge lamina model, ISO profile) on the approaches
        ``n0_law_delta_um``, with ``u = delta / delta_p``, the lamina exponent (finite difference,
        ``n_eff_lamina``) and the continuous one (r03 ``n_eff_roller``). ``s001_N0_St_zero_k``: :meth:`st_zero_k` of
        the NU210-like. R7: ``n_eff`` at the most loaded roller, ``s = 0``, per load; R8: ``Z Q_max / F_r`` at
        ``s = 0`` against Stribeck; R10: ``St(s = 0)`` against ``k``, phase range.
        """
        b = self.bearing(self.n0_geometry(), 0.0)
        law, dp = self.roller_law(b), self.roller_groups(b, 1.0)["delta_p_mm"]
        table = [{"delta_um": float(d), "u": 1e-3 * d / dp, "Q_N": float(law(np.array([1e-6 * d]))[0]),
                  "n_eff_lamina": self.n_eff_lamina(law, 1e-6 * d), "n_eff_cont": n_eff_roller(1e-3 * d / dp)}
                 for d in self.inputs.n0_law_delta_um]
        st_k = self.st_zero_k(b)
        zero = {k["Fr_N"]: k for k in run.judge if k.get("judged") and k["s_um"] == 0.0}
        st = {c["Fr_N"]: c["stribeck"] for c in run.cases if c["s_um"] == 0.0 and "stribeck" in c}
        rows = [criterion(self, "N0", "R7", "n_eff at the most loaded roller, s = 0: continuous n_eff(u) (r03) "
                          "[40-lamina finite difference]", None,
                          "; ".join(f"F_r {Fr / 1e3:g} kN: u {k['u_max']:.4f}, {k['n_eff']:.3f} [{k['n_eff_lamina']:.3f}]"
                                    for Fr, k in sorted(zero.items()))),
                criterion(self, "N0", "R8", "Z Q_max / F_r at s = 0 against Stribeck (Harris Eq. 7.25) and the "
                          "continuous ring (D5)", None,
                          "; ".join(f"F_r {Fr / 1e3:g} kN: {v:.4f} (continuous {zero[Fr]['St_cont']:.4f})"
                                    for Fr, v in sorted(st.items()))
                          + f" vs {stribeck_constant(n=1.1):.4f} (n = 1.1), {stribeck_constant(n=10 / 9):.4f} (10/9)"),
                criterion(self, "N0", "R10", "St(s = 0) against k = F_r / C0: AxisForge (phase 0), r03 at phase pi/Z, "
                          "continuous ring", None,
                          f"k {st_k[0]['k']:g}-{st_k[-1]['k']:g}: continuous {st_k[0]['St_cont']:.3f}-"
                          f"{st_k[-1]['St_cont']:.3f}; phase 0 {st_k[0]['St_AF']:.3f}-{st_k[-1]['St_AF']:.3f}; phase "
                          f"pi/Z {st_k[0]['St_phase_half']:.3f}-{st_k[-1]['St_phase_half']:.3f}; max phase spread "
                          f"{max(abs(r['St_AF'] / r['St_phase_half'] - 1) for r in st_k):.2%}")]
        return {"s001_N0_roller_law": table, "s001_N0_St_zero_k": st_k}, rows

    def similarity(self) -> list[dict]:
        """C8: the states ``(s_hat_p, F_hat)`` of ``c8_states`` built on one geometry per envelope (``D_we`` the
        middle fraction, ``Z = c8_Z``, ``n_s``): ``s = 2 s_hat_p delta_p``, ``F_r = F_hat Z c_L delta_p^(10/9)``.
        D5: the lamina model depends on the geometry only through ``(s_hat_p, F_hat, Z, n_s)``, so ``eps`` and
        ``St`` must not depend on the envelope. Solved with ``c8_tol``."""
        out, Zc = [], self.inputs.c8_Z
        for env, (d, D, B) in self.envelopes.items():
            frac = self.inputs.dwe_over_section[len(self.inputs.dwe_over_section) // 2]   # the middle fraction
            Dw = round(frac * 0.5 * (D - d), 3)                  # this product order (bit-equal with fc17302)
            g = {"envelope": env, "Dw": Dw, "Lwe": round(self.inputs.lwe_over_B * B, 3), "Dpw": 0.5 * (d + D),
                 "Z": Zc, "n_s": self.inputs.n_s, "label": f"{env}_Dwe{Dw:g}_Z{Zc}"}
            for s_hat_p, F_hat in self.inputs.c8_states:
                dp = 0.0007 * g["Dw"]
                b = self.bearing(g, 2.0 * s_hat_p * dp)
                Fr = F_hat * Zc * float(b.cL) * dp ** (10.0 / 9.0)
                res = self.solve(b, Fr, tol=self.inputs.c8_tol)
                Q = float(np.max(res.row.Q_j))
                dr = float(res.delta_r)
                out.append({"envelope": env, "Dwe_mm": g["Dw"], "Lwe_mm": g["Lwe"], "s_hat_p": s_hat_p,
                            "F_hat": F_hat,
                            **{k: v for k, v in self.roller_groups(b, Fr).items() if k != "delta_p_mm"},
                            "u_r": dr / dp, "epsilon": 0.5 * (1.0 - float(b.s) / (2.0 * dr)), "St": Zc * Q / Fr,
                            "residual_rel": float(res.residual) / Fr})
        return out

    def n1_analyses(self, run) -> tuple[dict, list]:
        """N1 tables beside the cases: geometries with their ratings against the catalogue, C8 (similarity), the
        continuous surface at the load classes and the A1 / A4 boundaries for the figures.

        ``s001_N1_geometries``: per geometry the study C, C0 and the SKF catalogue C, C0 (ASSUMED geometry:
        comparison only), ``L_we / D_we``, ``delta_p``. ``s001_N1_C8``: :meth:`similarity`. ``s001_N1_surface``: the
        continuous ring (r03 ``ring_roller``) on ``n1_surface_s_hat_p`` at the median ``F_hat`` of each ``k`` class.
        ``s001_N1_boundaries``: per ``F_hat`` of ``n1_boundary_F_hat`` the ``s_hat_p`` where ``St = 5`` (A1) on the
        continuous surface, and per ``s_hat_p`` the ``F_hat`` where ``St F_hat = 5 F_hat(k = 1)`` (A4, geometry
        factor of the median geometry). Rows: C8 (PASS within ``TOL_C8``), R11 (catalogue ratio), R12 (A1 boundary).
        """
        cases = [c for c in run.cases if "error" not in c]
        geo = {}
        for c in cases:
            key = (c["envelope"], c["Dw_mm"], c["Z"])
            if key not in geo:
                geo[key] = {"envelope": c["envelope"], "Dwe_mm": c["Dw_mm"], "Lwe_mm": c["Lwe_mm"], "Z": c["Z"],
                            "gamma": c["gamma"], "Lwe_over_Dwe": c["Lwe_mm"] / c["Dw_mm"],
                            "delta_p_um": 1e3 * c["delta_p_mm"],
                            "gap_over_dwe": c["gap_over_dwe"], "C_kN": c["C_N"] / 1e3, "C0_kN": c["C0_N"] / 1e3,
                            "C_catalogue_kN": c["C_catalogue_kN"], "C0_catalogue_kN": c["C0_catalogue_kN"],
                            "C_over_catalogue": c["C_N"] / 1e3 / c["C_catalogue_kN"],
                            "C0_over_catalogue": c["C0_N"] / 1e3 / c["C0_catalogue_kN"],
                            "F_hat_per_k": c["F_hat"] / c["k"]}
        sim = self.similarity()
        spread = 0.0
        for s_hat_p, F_hat in self.inputs.c8_states:
            rows = [r for r in sim if r["s_hat_p"] == s_hat_p and r["F_hat"] == F_hat]
            for q in ("epsilon", "St"):
                vals = [r[q] for r in rows]
                spread = max(spread, (max(vals) - min(vals)) / abs(np.mean(vals)))
        surface = []
        for k in self.inputs.k_classes:
            F_hat = float(np.median([c["F_hat"] for c in cases if c["k"] == k]))
            for s_hat_p in self.inputs.n1_surface_s_hat_p:
                r = ring_roller(float(s_hat_p), F_hat)
                surface.append({"k": k, "F_hat": F_hat, "s_hat_p": float(s_hat_p), "epsilon": r["epsilon"],
                                "St": r["St"], "u_max": r["u_max"]})
        f1 = float(np.median([g["F_hat_per_k"] for g in geo.values()]))     # F_hat at k = 1, median geometry
        bounds = []
        for F_hat in self.inputs.n1_boundary_F_hat:
            F_hat = float(F_hat)
            a1 = brentq(lambda x: ring_roller(x, F_hat)["St"] - 5.0, 0.0, 200.0, xtol=1e-6)
            bounds.append({"F_hat": F_hat, "k": F_hat / f1, "s_hat_p_A1": a1})
        for b in bounds:                                                     # A4: F_hat St(s_hat_p, F_hat) = 5 f1
            s = b["s_hat_p_A1"]
            b["F_hat_A4"] = brentq(lambda F: F * ring_roller(s, F)["St"] - 5.0 * f1, 0.2 * f1, 2.0 * f1, xtol=1e-8)
            b["k_A4"] = b["F_hat_A4"] / f1
        cat = [g["C_over_catalogue"] for g in geo.values()], [g["C0_over_catalogue"] for g in geo.values()]
        # A4 in u: Q_max = Q_lim = C0 / (0.2 Z) is Phi(u_max) = 5 F_hat(k = 1), per geometry
        u_a4 = [brentq(lambda u: phi_roller(u) - 5.0 * g["F_hat_per_k"], 1.0, 100.0, xtol=1e-10) for g in geo.values()]
        rows = [criterion(self, "N1", "C8", "similarity: equal (s_hat_p, F_hat, Z, n_s) on every envelope give equal "
                          "eps and St (D5)", spread <= TOL_C8,
                          f"max relative spread {spread:.1e} over {len(self.envelopes)} envelopes x "
                          f"{len(self.inputs.c8_states)} states"),
                criterion(self, "N1", "R11", "ratings of the ASSUMED geometry against the SKF catalogue (Explorer), "
                          "comparison only", None,
                          f"C/C_cat {min(cat[0]):.2f}-{max(cat[0]):.2f}; C0/C0_cat {min(cat[1]):.2f}-{max(cat[1]):.2f} "
                          f"over {len(geo)} geometries"),
                criterion(self, "N1", "R12", "A1 boundary St = 5 on the continuous surface: s_hat_p at F_hat; A4 in "
                          "u_max", None,
                          "; ".join(f"F_hat {b['F_hat']:.3g}: {b['s_hat_p_A1']:.2f}" for b in bounds[::3])
                          + f"; A4 at u_max {min(u_a4):.1f}-{max(u_a4):.1f} (Phi(u) = 5 F_hat(k = 1))")]
        return {"s001_N1_geometries": list(geo.values()), "s001_N1_C8": sim, "s001_N1_surface": surface,
                "s001_N1_boundaries": bounds}, rows

    # ------------------------------------------------------------------------------- N2 (r03, units of D5)
    def n2_phase_sweep(self) -> list[dict]:
        """N2a and N2b records, one per ``(Z, F_hat, s_hat_p, psi_0)`` (law :meth:`phi_fast`).

        Fields: ``Z``, ``F_hat``, ``s_hat_p``, ``phase_frac``; continuous ring: ``St_cont``, ``eps_cont``, ``N_zone``
        (``Z psi_l / pi``); 1-DOF: ``St``, ``eps``, ``transverse_over_Fr``, ``dev = St_cont / St - 1``
        (``J_r,disc / J_r,cont - 1``); 2-DOF: ``St_2dof``, ``theta_2dof_deg``, ``converged_2dof``,
        ``residual_2dof``.
        """
        phases, out = self.inputs.n2_phases, []
        for F_hat in self.inputs.n2_F_hat:
            for s_hat_p in self.inputs.n2_s_hat_p:
                c = _ring_roller(s_hat_p, F_hat)
                for Z in self.inputs.n2_Z_band:
                    for i in range(phases):
                        frac = i / (phases - 1)
                        one = N2.ring_1dof(Z, frac, s_hat_p, F_hat, self.phi_fast)
                        two = N2.solve_2dof(Z * F_hat, one["psi"], n=_A, clearance=2.0 * s_hat_p, guess=one["u_r"],
                                            law=self.phi_fast, energy=self.energy_fast)
                        st2 = float(np.max(two["Q_N"])) / F_hat
                        out.append({"Z": Z, "F_hat": F_hat, "s_hat_p": s_hat_p, "phase_frac": frac,
                                    "St_cont": c["St"], "eps_cont": c["epsilon"],
                                    "N_zone": Z * c["psi_l_rad"] / math.pi,
                                    "St": one["St"], "eps": one["eps"], "transverse_over_Fr": one["transverse_over_Fr"],
                                    "dev": c["St"] / one["St"] - 1.0, "St_2dof": st2, "dev_2dof": c["St"] / st2 - 1.0,
                                    "theta_2dof_deg": two["theta_deg"], "converged_2dof": two["converged"],
                                    "residual_2dof": two["residual"]})
        return out

    def n2_band(self, sweep: list[dict]) -> list[dict]:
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

    def n2_limits(self, band: list[dict], sweep: list[dict]) -> list[dict]:
        """``N_zone`` above which ``|J_r,disc / J_r,cont - 1| <= tol`` over every phase and ``Z``
        (``N2.n_zone_limits``), per ``F_hat`` and over all ``F_hat``."""
        tols, out = self.inputs.n2_tolerances, []
        for F_hat in self.inputs.n2_F_hat:
            lim = N2.n_zone_limits([r for r in band if r["F_hat"] == F_hat], "N_zone", "dev_abs_max", tols)
            out.append({"F_hat": F_hat, **{f"N_zone_{t:g}": lim[t] for t in tols}})
        # over all F_hat (0.1-2; N1 reaches 0.015): the largest limit of the parts, an upper bound of the union limit
        # within one grid step (n_zone_limits on the merged records would depend on the order of records with equal
        # N_zone, e.g. s = 0 of one Z at every F_hat)
        out.append({"F_hat": "all", **{f"N_zone_{t:g}": max(r[f"N_zone_{t:g}"] for r in out) for t in tols}})
        return out

    def ball_band(self) -> list[dict]:
        """The band of :meth:`n2_band` with the ball law ``Q = u^(3/2)`` (1-DOF, ``n2_Z_band``, ``n2_s_hat_p``, the
        phases): a power law has no load scale, so one ``F_hat`` (1) covers every load; the continuous reference is
        r03's continuous ring (``solve_ring_displacement(continuous=True)``, Eq. 7.20) at the same ``s``, ``F_r``."""
        phases, out = self.inputs.n2_phases, []
        for s_hat_p in self.inputs.n2_s_hat_p:
            for Z in self.inputs.n2_Z_band:
                c = solve_ring_displacement(float(Z), psi_rad=N2.azimuths(Z, 0.0), K_n=1.0, n=1.5,
                                            clearance_m=2.0 * s_hat_p, continuous=True)
                st_cont = 1.0 / c["J_r"]
                dev = [st_cont / N2.ring_1dof(Z, i / (phases - 1), s_hat_p, 1.0,
                                              lambda u: np.clip(np.asarray(u, dtype=float), 0.0, None) ** 1.5)["St"]
                       - 1.0 for i in range(phases)]
                out.append({"Z": Z, "F_hat": 1.0, "s_hat_p": s_hat_p, "N_zone": Z * c["psi_l_rad"] / math.pi,
                            "dev_phase0": dev[0], "dev_min": min(dev), "dev_max": max(dev),
                            "half_width": 0.5 * (max(dev) - min(dev)), "dev_abs_max": max(abs(x) for x in dev)})
        return out

    def compare_ball_band(self, band: list[dict], ball: list[dict]) -> list[dict]:
        """Band half-width and largest ``|dev|`` per ``N_zone`` bin (``N2.band_table``): rollers per ``F_hat`` beside
        the balls of :meth:`ball_band` (same procedure)."""
        out = []
        for b in N2.band_table(ball):
            lo, hi = b["N_zone_from"], b["N_zone_to"]
            row = {"N_zone_from": lo, "N_zone_to": hi, "ball_half_width_max": b["half_width_max"],
                   "ball_dev_abs_max": b["dev_abs_max"]}
            for F_hat in self.inputs.n2_F_hat:
                t = [r for r in N2.band_table([x for x in band if x["F_hat"] == F_hat]) if r["N_zone_from"] == lo]
                row[f"roller_half_width_max_F{F_hat:g}"] = t[0]["half_width_max"] if t else math.nan
                row[f"roller_dev_abs_max_F{F_hat:g}"] = t[0]["dev_abs_max"] if t else math.nan
            out.append(row)
        return out

    def phase_st(self, Z: int, s_hat_p: float, F_hat: float, n_s: int) -> list[float]:
        """``St`` of the 1-DOF ring over the ``n2_phases`` phases with the 40-lamina law (:meth:`lamina_phi`,
        ``n_s`` laminae) at ``(Z, s_hat_p, F_hat)``, units of D5."""
        phases = self.inputs.n2_phases
        law = functools.partial(self.lamina_phi, n_s=n_s)
        return [N2.ring_1dof(Z, i / (phases - 1), s_hat_p, F_hat, law)["St"] for i in range(phases)]

    def case_indicators(self, level: str, case: dict) -> dict:
        """``band_half_width`` in N2 only (José's decision 6): half-width over the phase of the band of the case's
        ``(Z, s_hat_p, F_hat)`` against the continuous ring (:meth:`phase_st`, 11 ring solves per case)."""
        if level != "N2":
            return {}
        st = self.phase_st(int(case["Z"]), case["s_hat_p"], case["F_hat"], int(case["n_s"]))
        cont = _ring_roller(case["s_hat_p"], case["F_hat"])["St"]
        dev = [cont / x - 1.0 for x in st]
        return {"band_half_width": 0.5 * (max(dev) - min(dev))}

    def n2_axisforge_band(self, n1) -> list[dict]:
        """Every AxisForge N1 case with ``s > 0`` against its own r03 band (1-DOF, ``n2_phases`` phases, law
        :meth:`lamina_phi` with the case's ``n_s``): the AxisForge ``St`` equals the phase-0 member (``TOL_B1``,
        relative), hence lies inside the band. Deviations are against the continuous ring (``St_cont`` of the N1
        judge). The ``s = 0`` points are skipped (no clearance: the band of the zero-clearance ring is N0's F12).
        Reads the N1 run in memory (``LevelRun``)."""
        cases = {c["case_id"]: c for c in n1.cases}
        out = []
        for k in n1.judge:
            if not k["judged"] or k["s_um"] == 0.0:
                continue
            Z, s_hat_p, F_hat = int(k["Z"]), float(k["s_hat_p"]), float(k["F_hat"])
            st = self.phase_st(Z, s_hat_p, F_hat, int(cases[k["case_id"]]["n_s"]))
            af = float(k["St_AF"])
            dev = [float(k["St_cont"]) / x - 1.0 for x in st]
            out.append({"case_id": k["case_id"], "Z": Z, "s_hat_p": s_hat_p, "F_hat": F_hat,
                        "N_zone": float(k["N_zone"]), "dev_AF": float(k["St_cont"]) / af - 1.0, "dev_min": min(dev),
                        "dev_max": max(dev), "phase0_err": abs(st[0] / af - 1.0),
                        "outside": max(min(st) / af - 1.0, af / max(st) - 1.0, 0.0),
                        "half_width": 0.5 * (max(dev) - min(dev))})
        return out

    def n2_records(self, sweep, band, limits, af) -> tuple[dict, list]:
        """The roller N2 tables and rows: R3 phase of the largest ``St`` (2-DOF); R4 1-DOF against 2-DOF; R5 the
        ``N_zone`` limits per ``F_hat``; R13 the band against the ball band at equal ``N_zone``."""
        balls = self.ball_band()
        comp = self.compare_ball_band(band, balls)
        tols, fhs, rows = self.inputs.n2_tolerances, self.inputs.n2_F_hat, []

        def add(cid, what, ok, detail):
            rows.append(criterion(self, "N2", cid, what, ok, detail))
        at0 = sum(r["max_at_phase0_2dof"] for r in band)
        add("R3", "phase of the largest St (2-DOF ring, law Phi)", None,
            f"phase 0 on {at0}/{len(band)} (Z, F_hat, s_hat_p); otherwise at psi_0/(pi/Z) = "
            f"{sorted({r['max_phase_frac_2dof'] for r in band if not r['max_at_phase0_2dof']})}")
        mid = [r for r in sweep if 0.0 < r["phase_frac"] < 1.0]
        add("R4", "1-DOF ring (r03) against the 2-DOF balance, off the symmetric phases", None,
            f"max |transverse| {max(abs(r['transverse_over_Fr']) for r in mid):.3f} F_r; |St_1DOF/St_2DOF - 1| max "
            f"{max(abs(r['St'] / r['St_2dof'] - 1) for r in mid):.2%}; 2-DOF converged "
            f"{sum(r['converged_2dof'] for r in sweep)}/{len(sweep)}")
        add("R5", "N_zone above which |J_r,disc/J_r,cont - 1| <= tol over all phases and Z, per F_hat", None,
            "; ".join(f"F_hat {r['F_hat']}: " + ", ".join(f"{t:.0%} {r[f'N_zone_{t:g}']:.2f}" for t in tols)
                      for r in limits))
        full = [r for r in comp if all(math.isfinite(r[f"roller_half_width_max_F{f:g}"]) for f in fhs)]
        add("R13", "band half-width, rollers (per F_hat) / balls (same procedure, law u^1.5), at equal N_zone", None,
            "; ".join(f"N_zone {r['N_zone_from']:g}-{r['N_zone_to']:g}: balls {r['ball_half_width_max']:.1%}, rollers "
                      + "/".join(f"{r[f'roller_half_width_max_F{f:g}']:.1%}" for f in fhs) for r in full[:8]))
        return {"s001_N2a_phase": sweep, "s001_N2b_band": band, "s001_N2b_limits": limits, "s001_N2b_ball_band": balls,
                "s001_N2b_band_vs_ball": comp, "s001_N2b_axisforge": af}, rows



# ------------------------------------------------------------------------------------------- figures
def _flat(name: str, quantity: str, x: str, xs, y: float) -> list[dict]:
    """A horizontal reference line as records (a limit value drawn over the range ``xs`` of the sweep)."""
    return [{x: float(v), "quantity": quantity, "y": y, "series": name, "source": "limit"} for v in xs]


def _figures_n0(fam, lv, out, fig_dir):
    """F3 J_r(eps) by F_r; F11 n_eff(u) of one roller; F12 St(s = 0) against k."""
    tag, figs = f"{fam.name}_{lv}", []
    figs.append(jr_curve(fam, out, "F3", fig_dir, jr_points_by_load(out),
                         [(N_LIGHT, "Eq. 7.20, n = 29/18 (light limit)"), (N_HEAVY, "Eq. 7.20, n = 10/9 (heavy limit)")],
                         caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, phase 0); "
                                 "Harris Eq. 7.22; the roller law lies between the two limits of D5 "
                                 "(n = 29/18 light, 10/9 heavy), the curves are bounds, not judges"))
    # F11: n_eff(u)
    law = out.tables["s001_N0_roller_law"]
    zero = sorted((k for k in out.judge if k.get("judged") and k["s_um"] == 0.0), key=lambda k: k["Fr_N"])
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
    figs.append(plot(fam, out, "F11", plots.load_zone_sweep,
        recs, fig_dir, variant=f"n_eff_{tag}", x="u", log_x=True,
        x_label=r"$u = \delta / \delta_p$,  $\delta_p = 0.0007\,D_{we}$", y_lim={"n": (1.05, 1.70)},
        panels={"n": r"$n_{eff} = d\ln Q / d\ln\delta$"}, markersize=2.5,
        colours={CONT: "k", f"29/18 = {N_LIGHT:.3f} (light limit)": "0.45", "1.5 (ball)": "0.65",
                 f"10/9 = {N_HEAVY:.3f} (heavy limit, ISO Eq. (34))": "0.45",
                 "AxisForge law, 40 laminae": "tab:blue", "most loaded roller, s = 0": "tab:red"},
        caption=f"{fam.name} {lv}: one roller, ISO/TS 16281 Eqs (36), (41), (42); line r03 n_eff(u) = u Phi'/Phi; markers "
                "AxisForge law, finite difference\n(ripple of the 40 laminae); continuous n_eff at the most loaded "
                f"roller: {pts}"))
    # F12: St(s = 0) against k
    st = out.tables["s001_N0_St_zero_k"]
    ks = [r["k"] for r in st]
    recs = [{"k": r["k"], "quantity": "St", "y": r["St_cont"], "series": CONT, "source": "r03 ring"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_phase_half"], "series": "phase pi/Z (r03, AxisForge law)",
              "source": "r03"} for r in st]
    recs += [{"k": r["k"], "quantity": "St", "y": r["St_AF"], "series": "phase 0", "source": "AxisForge"} for r in st]
    for name, n in ((f"n = 29/18: {stribeck_constant(n=N_LIGHT):.3f}", N_LIGHT),
                    (f"n = 10/9: {stribeck_constant(n=N_HEAVY):.3f} (Harris Eq. 7.25)", N_HEAVY)):
        recs += _flat(name, "St", "k", ks[::len(ks) - 1], stribeck_constant(n=n))
    c = next(c for c in out.cases if c["s_um"] == 0.0)
    c_over_c0 = c["C_iso281_N"] / c["C0_N"]
    spread = max(abs(r["St_AF"] / r["St_phase_half"] - 1.0) for r in st)
    figs.append(plot(fam, out, "F12", plots.load_zone_sweep,
        recs, fig_dir, variant=f"St_zero_k_{tag}", x="k", log_x=True,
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


def _figures_n1(fam, lv, out, fig_dir):
    """F13 the master surface eps(s_hat_p; F_hat) with the two limit curves; F14 St / 5 and the plane (s_hat_p, k)
    with the rule boundaries; F15 F_hat and St(s = 0) against k."""
    tag, figs, t = f"{fam.name}_{lv}", [], out.tables
    ok = [c for c in out.cases if "epsilon" in c and np.isfinite(c["epsilon"])]
    pos = [c for c in ok if c["s_hat_p"] > 0.0]
    judge = {k["case_id"]: k for k in out.judge if k.get("judged")}
    ks = sorted({c["k"] for c in ok})
    by_k = plots.sequential_colours(ks, cmap="viridis", fmt=lambda k: f"k = {k:g}")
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
    figs.append(plot(fam, out, "F13", plots.load_zone_sweep,
        recs, fig_dir, variant=f"surface_{tag}", log_x=True, x_lim=xlim, x="s_hat_p",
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
    cols = {"A1 boundary St = 5": "k", "A4 boundary Q_max = Q_lim": "0.4",
            **plots.categorical_colours(combo(c) for c in ordered)}
    recs = [{"s_hat_p": b["s_hat_p_A1"], "quantity": "k", "y": b["k"], "series": "A1 boundary St = 5",
             "source": "D5 surface"} for b in bnd]
    recs += [{"s_hat_p": b["s_hat_p_A1"], "quantity": "k", "y": b["k_A4"], "series": "A4 boundary Q_max = Q_lim",
              "source": "D5 surface"} for b in bnd]
    for c in ordered:
        recs += [{"s_hat_p": c["s_hat_p"], "quantity": "St5", "y": c["St_over_5"], "series": combo(c),
                  "source": "AxisForge"},
                 {"s_hat_p": c["s_hat_p"], "quantity": "k", "y": c["k"], "series": combo(c), "source": "AxisForge"}]
    top = 1.1 * max(c["St_over_5"] for c in pos)
    figs.append(plot(fam, out, "F14", plots.load_zone_sweep,
        recs, fig_dir, variant=f"limits_{tag}", log_x=True, x_lim=xlim, x="s_hat_p",
        x_label=r"$\hat s_p = s / (2\,\delta_p)$", log_y=("k",), limits={"St5": 1.0}, markersize=2.0,
        y_lim={"St5": (0.8, top)}, colours=cols,
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, top)},
                 "k": {f"A2: k < 0.02 C/C0 ({min(c_over_c0):.2f}-{max(c_over_c0):.2f})":
                       (0.02 * min(c_over_c0), 0.02 * max(c_over_c0))}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$", "k": r"$k = F_r / C_0$"},
        caption=f"{fam.name} {lv}: {len(pos)} runs (s > 0, phase 0) by all fired rules. Lines on the continuous "
                "surface of D5 (median geometry factor F_hat / k):\nA1 St = 5, A4 Q_max = Q_lim (Eq. 9.9); A2 band "
                "over C/C0; N_zone is an indicator (report), not a rule"))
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
    figs.append(plot(fam, out, "F15", plots.load_zone_sweep,
        recs, fig_dir, variant=f"F_hat_k_{tag}", log_x=True, x="k", log_y=("F",),
        x_label=r"$k = F_r / C_0$  ($C_0$ Harris Eq. 9.9)", markersize=2.5,
        panels={"F": r"$\hat F = F_r / (Z c_L \delta_p^{10/9})$", "St": r"$St = Z Q_{max} / F_r$, $s = 0$"},
        colours={ring_name: "k", lo_name: "k", hi_name: "0.4", n_l: "0.45", n_h: "0.45"},
        caption=f"{fam.name} {lv}: s = 0, {len(zero)} runs on {len(fpk)} geometries (phase 0), by envelope; upper: "
                "D5 Eq. F_hat(k) at the extreme geometry factors;\nlower: the continuous ring at the median factor; "
                "the phase pi/Z lowers St by 3-4 % (N0, F12)"))
    return figs


def _figures_n2(fam, lv, out, fig_dir):
    """F16 St over the phase against s_hat_p, one panel per F_hat (2-DOF ring, law Phi); F17 the band
    J_r,disc / J_r,cont - 1 against N_zone per F_hat, the ball band and the AxisForge N1 points; F18 St / 5 of the N2c
    AxisForge cases."""
    tag, figs, t = f"{fam.name}_{lv}", [], out.tables
    sweep, bnd, balls, af = t["s001_N2a_phase"], t["s001_N2b_band"], t["s001_N2b_ball_band"], t["s001_N2b_axisforge"]
    fhs = sorted({r["F_hat"] for r in sweep})
    zs = sorted({r["Z"] for r in sweep})
    zdraw = [z for z in zs if z in (9, 12, 15, 19)] or zs[:: max(1, len(zs) // 4)]
    cont = "continuous ring (D5)"
    cols = {cont: "k", **plots.sequential_colours(zdraw, fmt=lambda z: f"Z = {z}")}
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
    figs.append(plot(fam, out, "F16", plots.load_zone_sweep,
        recs, fig_dir, variant=f"phase_{tag}", x="s_hat_p", log_x=True, colours=cols,
        x_label=r"$\hat s_p = s / (2\,\delta_p)$", x_lim=(min(xs), max(xs)),
        panels={f"F{F:g}": rf"$St$, $\hat F$ = {F:g}" for F in fhs},
        caption=f"N2a, r03 with the roller law Phi of D5 (2-DOF ring): roller set rotated by psi_0 in [0, pi/Z] "
                f"({len({r['phase_frac'] for r in sweep})} phases); dashed max, dotted min over the phase;\n"
                f"Z {', '.join(map(str, zdraw))} drawn of {zs[0]}-{zs[-1]}; line the continuous ring"))
    by_f = {f"F_hat = {F:g}": c for F, c in zip(fhs, ("tab:blue", "tab:green", "tab:red"))}
    ball_name = "balls, law u^1.5 (same procedure)"
    cols = {"AxisForge N1 (phase 0)": "0.6", ball_name: "k", **by_f}
    recs = [{"N_zone": a["N_zone"], "quantity": "dev", "y": 100.0 * a["dev_AF"], "series": "AxisForge N1 (phase 0)",
             "source": "AxisForge"} for a in af]
    for F in fhs:
        for r in (r for r in bnd if r["F_hat"] == F and r["s_hat_p"] > 0.0):
            for src, key in (("max over phase", "dev_max"), ("min over phase", "dev_min")):
                recs.append({"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r[key], "series": f"F_hat = {F:g}",
                             "source": src})
    recs = [{"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r[key], "series": ball_name, "source": src}
            for r in balls if r["s_hat_p"] > 0.0
            for src, key in (("max over phase", "dev_max"), ("min over phase", "dev_min"))] + recs   # balls below
    lim5 = next(r for r in t["s001_N2b_limits"] if r["F_hat"] == "all")
    figs.append(plot(fam, out, "F17", plots.load_zone_sweep,
        recs, fig_dir, variant=f"band_{tag}", x="N_zone", x_label=r"$N_{zone} = Z \psi_l / \pi$",
        colours=cols, markersize=1.5, y_lim={"dev": (-30.0, 30.0)}, limits={"dev": 0.0},
        filled_sources=("max over phase", "min over phase"),
        x_marks={f"{tol:.0%}: {lim5[f'N_zone_{tol:g}']:.2f}": lim5[f"N_zone_{tol:g}"] for tol in (0.02, 0.05, 0.10)
                 if np.isfinite(lim5[f"N_zone_{tol:g}"])},
        panels={"dev": r"$J_{r,disc} / J_{r,cont} - 1$ [%]"},
        caption=f"N2b, r03 1-DOF ring, law Phi: max and min over the phase for each (Z {zs[0]}-{zs[-1]}, s_hat_p), "
                f"by F_hat; black: the same for balls (law u^1.5);\ngrey: {len(af)} AxisForge N1 runs "
                "(phase 0) against the continuous ring; vertical: N_zone above which every phase, Z and F_hat stays "
                "within the tolerance"))
    cases = [c for c in out.cases if c.get("s_hat_p", 0.0) > 0.0 and "St_over_5" in c]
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
    figs.append(plot(fam, out, "F18", plots.load_zone_sweep,
        recs, fig_dir, variant=f"st5_{tag}", x="s_hat_p", x_label=r"$\hat s_p = s / (2\,\delta_p)$",
        log_x=True, limits={"St5": 1.0}, colours=lines, x_lim=(xs[0], xs[-1]), y_lim={"St5": (0.75, top)},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, top)}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$"},
        caption=f"N2c: {len(cases)} AxisForge runs (phase 0), {len(envs)} envelopes (ASSUMED Z, D_we), clearance "
                "groups C2-C5 at both limits,\nP/C 0.02-0.2; lines the continuous ring of D5 at the lightest and "
                "heaviest P/C"))
    return figs



if __name__ == "__main__":       # python -m studies.s000_axisforge.s001_radial_load_distribution.cylindrical_roller.study
    CylindricalRollerStudy.main(prog="cylindrical_roller.study")
