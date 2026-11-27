"""s001 for deep groove ball bearings (balls, n = 3/2): ``DeepGrooveStudy`` and the ball-only level ``ConformityN3``.

Fixed by the AxisForge family: groove radii r_i = r_e = 0.52 Dw (``DeepGrooveBallFamily``); the data are
``DeepGrooveInputs``. N2 varies the phase of the ball set with r03 (AxisForge always puts a ball on the load line,
phase 0, review F1.1); r03 is dimensionless there: ``K_n = 1``, ``delta* = 1`` so ``F_r = Z``, and the clearance
``s = 2 s_hat`` (derivation D2).

- N2a (:meth:`DeepGrooveStudy.n2_phase_sweep`): ``psi_0`` in ``[0, pi/Z]`` for ``Z`` of ``n2_Z`` on the ``s_hat``
  grid; ``St = Z Q_max / F_r`` with the largest ACTUAL ball load and Harris's ``Q_line`` (the load on the load
  line). Two ring models: r03's one-degree-of-freedom ring (displacement along the load line, H6 of D1) and a
  two-degree-of-freedom ring (``N2.solve_2dof``: the displacement vector that balances ``F_r`` with zero
  transverse force).
- N2b (:meth:`DeepGrooveStudy.n2_band`): at fixed ``eps`` the deviation ``J_r,disc / J_r,cont - 1`` of the 1-DOF
  ring over the phase (``J_r,disc = F_r / (Z Q_max)``, actual ``Q_max``; ``J_r,cont`` Eq. 7.20), against
  ``N_zone = Z psi_l / pi``; ``N2.n_zone_limits`` gives the ``N_zone`` above which every phase stays within 2, 5,
  10 %; :meth:`DeepGrooveStudy.n2_axisforge_band` checks every AxisForge N1 point (phase 0) against the band.
- N2c: the AxisForge cases of the level and ``N2.st5_table``.
Units: AxisForge mm, N, rad; r03 SI (m, N).
"""
from __future__ import annotations

import functools
import math
from pathlib import Path

from axisforge.core.machine_elements.bearings import Bearing, BearingCatalog, DeepGrooveBallFamily
from axisforge.core.machine_elements.bearings.contact_models.iso16281 import PointContactStiffness
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import ISO16281BallSolver
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.validation import check_bearing_ready
import numpy as np

from studies.r00_analytical_references.r02_hertz_contact.hertz import hertz
from studies.r00_analytical_references.r03_load_zone import (ring_load_distribution, sjovall_integrals,
                                                              solve_ring_displacement)

from .._base import FamilyStudy, Level
from ..evaluation import TOL_C5, TOL_C6, Rules, criterion, eps_master
from ..study_levels import N0, N1, N2
from .inputs import DeepGrooveInputs


@functools.lru_cache(maxsize=None)
def cp_hertz(Dw: float, gamma: float, ri: float, re: float, E_MPa: float, nu: float) -> float:
    """Ball-raceway stiffness ``cp`` [N/mm^1.5] by exact Hertz (r02 ``hertz``, SlipPY ``hertz_full``; Johnson 1985
    Sec. 4.2): the ball on each raceway, approaches in series, ``cp = Q / (delta_i + delta_e)^1.5`` (ISO Eq. (10)).

    Same geometry as AxisForge's ``cp`` at ``gamma`` (AxisForge's ``D_w cos(alpha_0) / D_pw``): rolling-direction
    raceway radii ``D_w (1 - gamma) / (2 gamma)`` (inner, convex) and ``-D_w (1 + gamma) / (2 gamma)`` (outer,
    concave), groove radii ``-ri``, ``-re`` (concave); ``Dw, ri, re`` [mm], ``E_MPa`` [MPa]. ``cp`` does not
    depend on the load (``Q`` = 1 N is used). Module-level cache (a cache on a method would key on the study).
    """
    Q, r_ball = 1.0, 0.5e-3 * Dw
    d = sum(hertz((r_ball, r_ball), (r_roll, -1e-3 * r_groove), 1e6 * E_MPa, nu, Q).delta_m
            for r_roll, r_groove in ((1e-3 * Dw * (1 - gamma) / (2 * gamma), ri),
                                     (-1e-3 * Dw * (1 + gamma) / (2 * gamma), re)))
    return Q / (1e3 * d) ** 1.5


def _j_cont(eps: float, n: float) -> float:
    """Continuous ``J_r`` of Eq. 7.20 (r03) with ``eps`` clamped to [0, 0.5]."""
    return sjovall_integrals(min(max(eps, 0.0), 0.5), n=n)["J_r"]


class ConformityN3(Level):
    """N3, analytical, balls only: does the groove conformity change the master curve? The AxisForge family fixes
    ``f = 0.52``, so N3 has no AxisForge case.

    ``cp_tilde = cp / (E* D_w^0.5)`` against the groove conformities ``f_i``, ``f_e`` (``inputs.n3_f``) at
    ``inputs.n3_gamma``; exact Hertz (r02, :func:`cp_hertz`) and AxisForge ``PointContactStiffness`` (ISO/TS 16281
    Eq. (11), which takes any ``r_i``, ``r_e``; the family does not). ``D_w = 1`` mm, study steel. With
    ``F_a = 0`` the conformity enters Eq. 7.22 only through ``cp`` (derivation D2): it moves a case along the
    master curve ``eps(s_hat)`` (through ``delta*``), it does not change the curve. Criterion C6f: AxisForge
    Eq. (11) = exact Hertz within ``TOL_C6`` over every ``(gamma, f_i, f_e)``.
    """
    name = "N3"

    def cases(self, study) -> list[dict]:
        return []

    def analyses(self, study, run, data) -> tuple[dict, list]:
        E, nu, E_STAR = study.inputs.E_MPa, study.inputs.nu, study.inputs.E_STAR
        table = []
        for g in study.inputs.n3_gamma:
            ref = cp_hertz(1.0, g, 0.52, 0.52, E, nu)
            for fi in study.inputs.n3_f:
                for fe in study.inputs.n3_f:
                    cp_r02 = cp_hertz(1.0, g, fi, fe, E, nu)
                    cp_af = PointContactStiffness(1.0, 1.0 / g, g, fi, fe, 0.0, E, E, nu, nu).cp
                    table.append({"gamma": g, "f_i": fi, "f_e": fe, "cp_tilde_r02": cp_r02 / E_STAR,
                                  "cp_tilde_axisforge": cp_af / E_STAR, "af_over_r02_minus_1": cp_af / cp_r02 - 1.0,
                                  "r02_over_f052_minus_1": cp_r02 / ref - 1.0})
        c6 = max(abs(r["af_over_r02_minus_1"]) for r in table)
        span = [r["r02_over_f052_minus_1"] for r in table]
        rows = [{"family": study.name, "level": self.name, "id": "C6f", "verdict": "PASS" if c6 <= TOL_C6 else "FAIL",
                 "what": "AxisForge cp (Eq. (11)) = exact Hertz (r02) over f_i, f_e 0.51-0.54 and gamma",
                 "detail": f"max |cp/cp_r02 - 1| = {c6:.2e} over {len(table)} (gamma, f_i, f_e)"},
                {"family": study.name, "level": self.name, "id": "R9", "verdict": "RECORD",
                 "what": "cp_tilde(f_i, f_e) / cp_tilde(0.52, 0.52) - 1 (r02), f 0.51-0.54",
                 "detail": f"from {min(span):+.1%} to {max(span):+.1%}; master curve unchanged (D2), N3 not run "
                           "(the AxisForge family fixes f = 0.52)"}]
        return {"s001_N3_conformity": table}, rows


class DeepGrooveStudy(FamilyStudy):
    """s001 for deep groove ball bearings (Conrad assembly, single row), ``DeepGrooveInputs``.

    Ratings: C and C0 declared from ``study`` (the decision note of 2026-11-26 leaves the default open); N1 sets
    ``F_r = k C0`` and records ``Lambda = F_r / (Z E* D_w^2)`` (the exact collapse group).
    """
    name, kind, n = "deep_groove", "ball", 1.5
    INPUTS = DeepGrooveInputs
    LEVELS = (N0, N1, N2, ConformityN3)
    QUESTIONS = {
        "N0": "Does the clearance sweep of one bearing follow Harris Eq. 7.22?",
        "N1": "Do the geometries of the family collapse on eps(s_hat), and where do the ratings and the continuous "
              "integral stop applying?",
        "N2": "Where do the continuous integral (phase of the ball set) and the rating approximation Eq. 7.24 stop "
              "holding?",
        "N3": "Does the groove conformity change the master curve? (analytical: the AxisForge family fixes f = 0.52)"}
    GEOMETRY_GRID = ("dw_over_section", "phi_max_deg")
    C1_WHAT = "AxisForge = discrete Harris Eq. 7.17 (r03), element by element"
    C3_WHAT = "J_r depends on eps only: every F_r on the discrete curve J_r(eps)"
    C3_DETAIL = "max |J_r/J_r,disc - 1| = {c3:.2e}"
    C4_NOTE = "the finite-Z effect A1 of derivation D1, at phase 0)"
    B1_WHAT = "AxisForge N1 points (phase 0) inside the r03 band over the phase, = its phase-0 member"
    B1_DETAIL = "{n} points; max outside {outside:.1e}, max |R1 - dev(0)| {p0:.1e}"

    # ------------------------------------------------------------------------------- one case
    def solve(self, bearing, Fr_N: float, *, tol: float | None = None):
        """``ISO16281BallSolver.solve_contact`` (ISO/TS 16281 Eqs (12)-(17)), ``F_a = 0``, initial guesses 0
        (AxisForge's own), after the readiness check that ``solve()`` runs first. A call of the AxisForge solver,
        kept as a hook because the two families call ``solve_contact`` with different arguments."""
        check_bearing_ready(bearing, bearing.label, ISO16281BallSolver.CAPABILITY)
        solver = ISO16281BallSolver() if tol is None else ISO16281BallSolver(tol=tol)
        return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, Fa=0.0, delta_r_init=0.0, delta_a_init=0.0,
                                    psi=0.0, phi_Fr=0.0)

    def bearing(self, geometry: dict, s_mm: float) -> Bearing:
        """Deep groove ball bearing in the ISO 15 envelope of ``geometry`` (``Dw``, ``Z``), unsolved."""
        env, Dw, Z = geometry["envelope"], geometry["Dw"], geometry["Z"]
        d, D, B = self.envelopes[env]
        Dpw = 0.5 * (d + D)
        if Dpw * math.sin(math.pi / Z) <= Dw:
            raise ValueError(f"{Z} balls of {Dw} mm do not fit on the pitch circle {Dpw} mm")
        return Bearing.assemble(family=DeepGrooveBallFamily(),
                                catalog=BearingCatalog(d=d, D=D, b=B, designation=f"{env}-like",
                                                       arrangement="locating", label=geometry.get("label") or env),
                                geometry=dict(Dw=Dw, Dpw=Dpw, Z=Z, s=s_mm, **self.steel))

    def groups(self, bearing, result, Fr_N: float) -> dict:
        """``Q_line_N = cp (delta_r - s/2)^n``, Harris's ``Q_max`` of Eqs 7.15-7.22, the load of a (possibly
        virtual) element on the load line; it equals ``Q_max_N`` at phase 0 (AxisForge always puts an element
        there, review F1.1) and differs as soon as the phase varies (N2a); the groups of derivation D2:
        ``delta_star_mm = (F_r / (Z cp))^(1/n)`` (the approach that would carry ``F_r`` with ``J_r = 1``,
        Eq. 7.22), ``s_hat = (s/2) / delta_star`` and ``cp_tilde = cp / (E* D_w^0.5)`` (``cp`` ISO Eq. (13)
        [N/mm^1.5], Johnson's ``E*`` of the inputs [MPa], ``D_w`` [mm]: dimensionless); the free contact angle
        ``alpha_0_deg``, AxisForge's ``gamma_af = D_w cos(alpha_0) / D_pw`` (the gamma ``cp`` is computed with) and
        ``C5_delta_a_err_mm = |delta_a + A sin(alpha_0)|``."""
        cp, s, dr, Z = float(bearing.cp), float(bearing.s), float(result.delta_r), int(bearing.Z)
        delta_star = (Fr_N / (Z * cp)) ** (1.0 / self.n)
        return dict(alpha_0_deg=math.degrees(bearing.alpha_0), gamma_af=float(bearing.gamma),
                    Q_line_N=cp * max(dr - 0.5 * s, 0.0) ** self.n,
                    delta_star_mm=delta_star, s_hat=0.5 * s / delta_star,
                    cp_tilde=cp / (self.inputs.E_STAR * math.sqrt(float(bearing.Dw))),
                    C5_delta_a_err_mm=abs(float(result.delta_a) + bearing.A * math.sin(bearing.alpha_0)))

    # ------------------------------------------------------------------------------- the domain
    @staticmethod
    def z_rule(Dw: float, Dpw: float, phi_max_deg: float) -> int:
        """Largest ball count with assembly angle 2 (Z - 1) Dw / Dpw <= phi_max (Harris 2007 vol. 1 Eq. 1.1)."""
        return 1 + math.floor(math.radians(phi_max_deg) * Dpw / (2.0 * Dw))

    def geometry(self, envelope: str, fraction: float, phi_max_deg: float) -> dict:
        d, D, _ = self.envelopes[envelope]
        Dpw, section = 0.5 * (d + D), 0.5 * (D - d)
        Dw = round(fraction * section, 3)
        Z = self.z_rule(Dw, Dpw, phi_max_deg)
        return {"envelope": envelope, "d": d, "Dw": Dw, "Dpw": Dpw, "Z": Z, "label": f"{envelope}_Dw{Dw:g}_Z{Z}"}

    def case_tags(self, level: str, geometry: dict, s_um: float, Fr_N: float, **extra) -> dict:
        g = geometry
        d, D, _ = self.envelopes[g["envelope"]]
        Dpw, Dw, Z = 0.5 * (d + D), g["Dw"], g["Z"]
        origin = {k: g[k] for k in self.GEOMETRY_GRID if k in g}          # N1: the joined origins
        return {"family": self.name, "level": level, "envelope": g["envelope"], "Dw_mm": Dw, "Dpw_mm": Dpw, "Z": Z,
                "gamma": Dw / Dpw, "s_um": s_um, "s_over_Dw": 1e-3 * s_um / Dw, "Fr_N": Fr_N,
                "Lambda": Fr_N / (Z * self.inputs.E_STAR * Dw**2), **origin, **extra}

    # ------------------------------------------------------------------------------- judge
    def judge_case(self, bearing, case: dict, Q, phi, common: dict) -> dict:
        """r03 with ``K_n = cp`` (ISO ``cp`` [N/mm^1.5] as r03's ``K_n`` [N/m^1.5]: ``cp (1e3)^1.5``), ``n = 3/2``:
        C1 element by element; R2 against the master curve ``eps(s_hat)`` (D2); C6 ``cp`` against exact Hertz
        (r02, :func:`cp_hertz`)."""
        eps = case["epsilon"]
        ring = solve_ring_displacement(case["Fr_N"], psi_rad=phi, K_n=float(bearing.cp) * 1e3 ** 1.5, n=self.n,
                                       clearance_m=1e-6 * case["s_um"])
        e_cont = eps_master(case["s_hat"], n=self.n)
        cp_r02 = cp_hertz(float(bearing.Dw), float(bearing.gamma), float(bearing.ri), float(bearing.re),
                          float(bearing.e1), float(bearing.nu1))
        return dict(r03_delta_r_um=1e6 * ring["delta_r_m"],
                    C1_dQ_over_Qmax=float(np.max(np.abs(Q - ring["Q_N"])) / case["Q_max_N"]),
                    s_hat=case["s_hat"], epsilon_master=e_cont, R2_eps_minus_master=eps - e_cont,
                    N_zone=case["N_zone"], cp_r02=cp_r02, C6_cp_rel=float(bearing.cp) / cp_r02 - 1.0)

    def family_criteria(self, level: str, js: list[dict], solved: list[dict]) -> tuple[list, list]:
        """C5 (ring axially centred), C6 (``cp`` per geometry) before R1; R2 (master curve) after it."""
        c5 = max(c["C5_delta_a_err_mm"] for c in solved)
        geo = {k["cp_r02"]: k["C6_cp_rel"] for k in js}          # one entry per geometry (D_w, gamma, r_i, r_e)
        c6 = [abs(v) for v in geo.values()]
        r2 = [k["R2_eps_minus_master"] for k in js]
        return ([criterion(self, level, "C5", "ring axially centred under F_a = 0: delta_a = -A sin(alpha_0) "
                           "(Eq. (12) -> Harris 7.10)", c5 <= TOL_C5, f"max |delta_a + A sin(alpha_0)| = {c5:.1e} mm"),
                 criterion(self, level, "C6", "stiffness: AxisForge cp (ISO/TS 16281 Eq. (11)) = exact Hertz (r02), "
                           "per geometry", max(c6) <= TOL_C6,
                           f"max |cp/cp_r02 - 1| = {max(c6):.2e} over {len(geo)} geometries")],
                [criterion(self, level, "R2", "distance to the continuous master curve eps(s_hat) (derivation D2; "
                           "finite Z at phase 0, as R1)", None,
                           f"eps - eps_cont(s_hat) from {min(r2):+.4f} to {max(r2):+.4f}")])

    def figures(self, level: str, run, fig_dir: Path) -> list[Path]:
        from . import figures
        return figures.figures(self, level, run, Path(fig_dir))

    # ------------------------------------------------------------------------------- N2 (r03)
    def n2_phase_sweep(self) -> list[dict]:
        """N2a records, one per ``(Z, s_hat, psi_0)``: 1-DOF (r03 ``solve_ring_displacement``) and 2-DOF rings.

        Fields: ``Z``, ``s_hat``, ``phase_frac`` (``psi_0 Z / pi``), ``psi0_deg``; 1-DOF: ``eps``, ``N_zone``,
        ``St`` (actual ``Q_max``), ``St_line`` (``Q_line``, Harris), ``transverse_over_Fr`` (the force across the
        load line the 1-DOF ring leaves unbalanced), ``dev`` (``J_r / J_r,cont(eps) - 1``); 2-DOF: ``St_2dof``,
        ``eps_2dof``, ``N_zone_2dof``, ``dev_2dof``, ``theta_2dof_deg`` (displacement direction), ``residual_2dof``,
        ``converged_2dof``; ``St_cont`` = ``1 / J_r,cont`` at the 1-DOF ``eps``.
        """
        n, phases, out = self.n, self.inputs.n2_phases, []
        for Z in self.inputs.n2_Z:
            for s_hat in self.inputs.n2_s_hat:
                for i in range(phases):
                    frac = i / (phases - 1)
                    psi, Fr, c = N2.azimuths(Z, frac), float(Z), 2.0 * s_hat
                    one = solve_ring_displacement(Fr, psi_rad=psi, K_n=1.0, n=n, clearance_m=c)
                    two = N2.solve_2dof(Fr, psi, n=n, clearance=c, guess=one["delta_r_m"])
                    eps, eps2 = one["epsilon"], two["eps"]
                    st, st2 = Z * float(one["Q_N"].max()) / Fr, Z * float(two["Q_N"].max()) / Fr
                    out.append({"Z": Z, "s_hat": s_hat, "phase_frac": frac,
                                "psi0_deg": math.degrees(frac * math.pi / Z),
                                "eps": eps, "N_zone": Z * math.acos(1.0 - 2.0 * eps) / math.pi,
                                "St": st, "St_line": Z * one["Q_max_N"] / Fr, "St_cont": 1.0 / _j_cont(eps, n),
                                "transverse_over_Fr": N2.forces(one["Q_N"], psi)[1] / Fr,
                                "dev": (1.0 / st) / _j_cont(eps, n) - 1.0,
                                "St_2dof": st2, "eps_2dof": eps2,
                                "N_zone_2dof": Z * math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * eps2))) / math.pi,
                                "dev_2dof": (1.0 / st2) / _j_cont(eps2, n) - 1.0, "theta_2dof_deg": two["theta_deg"],
                                "residual_2dof": two["residual"], "converged_2dof": two["converged"]})
        return out

    def n2_phase_of_max(self, sweep: list[dict]) -> list[dict]:
        """Per ``(Z, s_hat)``: the phase of the largest ``St`` for each ring model, and whether it is phase 0."""
        out = []
        for Z in self.inputs.n2_Z:
            for s_hat in self.inputs.n2_s_hat:
                rows = [r for r in sweep if r["Z"] == Z and r["s_hat"] == s_hat]
                rec = {"Z": Z, "s_hat": s_hat, "N_zone_phase0": rows[0]["N_zone"]}
                for key, tag in (("St", "1dof"), ("St_2dof", "2dof")):
                    top = max(rows, key=lambda r: r[key])
                    rec.update({f"max_phase_frac_{tag}": top["phase_frac"],
                                f"max_at_phase0_{tag}": rows[0][key] >= top[key] * (1.0 - 1e-12),
                                f"St_spread_{tag}": top[key] / min(r[key] for r in rows) - 1.0})
                out.append(rec)
        return out

    def dev_at(self, eps: float, Z: int, frac: float) -> float:
        """``J_r,disc / J_r,cont - 1`` of the 1-DOF ring at ``eps`` (``delta_r = 1``, ``s = 2 (1 - 2 eps)``); NaN
        when no ball is inside the load zone at this phase (the ring cannot carry a load at this ``eps``)."""
        psi = N2.azimuths(Z, frac)
        ring = ring_load_distribution(1.0, psi_rad=psi, K_n=1.0, n=self.n, clearance_m=2.0 * (1.0 - 2.0 * eps))
        q = float(ring["Q_N"].max())
        return ring["Fr_N"] / (Z * q) / _j_cont(eps, self.n) - 1.0 if q > 0.0 else math.nan

    def n2_band(self, sweep: list[dict]) -> list[dict]:
        """N2b records, one per ``(Z, eps)``: the deviation over the phase (1-DOF ring at fixed ``eps``, not the
        sweep).

        ``Z`` of ``n2_Z_band``. Fields: ``Z``, ``eps``, ``psi_l_deg``, ``N_zone``, ``dev_phase0``, ``dev_min``,
        ``dev_max``, ``half_width`` (``(max - min)/2``), ``dev_abs_max`` (two-sided; inf when a phase has no ball in
        the zone), ``dev_unsafe`` (``min(dev_min, 0)``: the continuous ``J_r`` too large, i.e. ``Q_max``
        underestimated).
        """
        phases, out = self.inputs.n2_phases, []
        for Z in self.inputs.n2_Z_band:
            for psi_l in self.inputs.n2_psi_l_deg:
                eps = 0.5 * (1.0 - math.cos(math.radians(psi_l)))
                d = [self.dev_at(eps, Z, i / (phases - 1)) for i in range(phases)]
                ok = [x for x in d if math.isfinite(x)]
                out.append({"Z": Z, "eps": eps, "psi_l_deg": psi_l, "N_zone": Z * psi_l / 180.0, "dev_phase0": d[0],
                            "dev_min": min(ok), "dev_max": max(ok), "half_width": 0.5 * (max(ok) - min(ok)),
                            "dev_unsafe": min(min(ok), 0.0) if len(ok) == len(d) else -math.inf,
                            "dev_abs_max": max(abs(x) for x in d) if len(ok) == len(d) else math.inf,
                            "phases_without_ball": len(d) - len(ok)})
        return out

    def n2_limits(self, band: list[dict], sweep: list[dict]) -> list[dict]:
        """Per tolerance the ``N_zone`` limit of the 1-DOF band, of the 2-DOF sweep (``Z`` of ``n2_Z``), their larger
        and the limit of the unsafe side only."""
        tols = self.inputs.n2_tolerances
        lim_1 = N2.n_zone_limits(band, "N_zone", "dev_abs_max", tols)
        lim_2 = N2.n_zone_limits(sweep, "N_zone_2dof", "dev_2dof", tols)
        lim_u = N2.n_zone_limits(band, "N_zone", "dev_unsafe", tols)
        return [{"tol": t, "N_zone_1dof_band": lim_1[t], "N_zone_2dof_sweep": lim_2[t],
                 "N_zone_limit": max(lim_1[t], lim_2[t]) if math.isfinite(lim_2[t]) else lim_1[t],
                 "N_zone_unsafe_side": lim_u[t]} for t in tols]

    def n2_axisforge_band(self, n1) -> list[dict]:
        """Every AxisForge N1 case (phase 0) against the r03 band at its ``Z`` and ``eps``: ``R1``
        (``J_r / J_r,cont - 1`` of the judge) inside ``[dev_min, dev_max]`` over the phase within ``TOL_B1``, and
        equal to the phase-0 member. Reads the judge records of the N1 run (``LevelRun``)."""
        phases, out = self.inputs.n2_phases, []
        for k in n1.judge:
            if not k["judged"] or k["s_um"] == 0.0:
                continue
            Z, eps = int(k["Z"]), float(k["epsilon"])
            d = [self.dev_at(eps, Z, i / (phases - 1)) for i in range(phases)]
            ok = [x for x in d if math.isfinite(x)]
            r1 = float(k["R1_rel_to_continuous"])
            out.append({"case_id": k["case_id"], "Z": Z, "eps": eps, "N_zone": float(k["N_zone"]), "R1": r1,
                        "dev_min": min(ok), "dev_max": max(ok), "dev_phase0": d[0],
                        "outside": max(min(ok) - r1, r1 - max(ok), 0.0), "phase0_err": abs(r1 - d[0])})
        return out

    def n2_records(self, sweep, band, limits, af) -> tuple[dict, list]:
        """The ball N2 tables and rows: B2 the A3 limit of ``Rules`` equals the 5 % limit of this run; R3 phase of
        the largest ``St`` (both rings); R4 1-DOF against 2-DOF ring; R5 the ``N_zone`` limits (2, 5, 10 %)."""
        pmax = self.n2_phase_of_max(sweep)
        rows = []

        def add(cid, what, ok, detail):
            rows.append(criterion(self, "N2", cid, what, ok, detail))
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
        tables = {"s001_N2a_phase": sweep, "s001_N2a_phase_of_max": pmax, "s001_N2b_band": band,
                  "s001_N2b_band_table": N2.band_table(band), "s001_N2b_limits": limits, "s001_N2b_axisforge": af}
        return tables, rows


def main(argv=None) -> None:
    """``python -m studies.s000_axisforge.s001_radial_load_distribution.deep_groove.study`` (the deep groove only)."""
    from ..study import main as run_all
    run_all(["--family", DeepGrooveStudy.name, *(argv or [])])


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
