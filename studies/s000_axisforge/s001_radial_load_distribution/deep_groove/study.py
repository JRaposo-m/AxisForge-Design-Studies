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

from studies.references.r_analytical.r100_dry_contact.r101_hertz_contact.hertz import hertz
from studies.references.r_analytical.r000_axisforge.r002_load_zone import (ring_load_distribution, sjovall_integrals,
                                                              solve_ring_displacement)

from studies.outputs.l000_axisforge.plots import bearing_loads as plots

from .._base import FamilyStudy, Level
from ..evaluation import TOL_C5, TOL_C6, criterion, eps_master, s_hat_at_st, s_hat_master
from ..outputs import jr_curve, jr_points_by_load, plot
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
    AXISFORGE_CASES = False

    def cases(self, study) -> list[dict]:
        return []

    def figures(self, study, run, fig_dir: Path) -> list[Path]:
        """F10: ``cp_tilde`` against the groove conformity f, relative to f_i = f_e = 0.52, at the gamma of the
        6210-like; lines exact Hertz (r02), markers AxisForge Eq. (11)."""
        fam, lv, out = study, self.name, run
        table = out.tables["s001_N3_conformity"]
        g = sorted({r["gamma"] for r in table}, key=lambda x: abs(x - 12.7 / 70.0))[0]
        rows = [r for r in table if r["gamma"] == g]
        ref = next(r["cp_tilde_r02"] for r in rows if r["f_i"] == 0.52 and r["f_e"] == 0.52)
        cuts = {"f_i = f_e = f": lambda r: r["f_i"] == r["f_e"], "f_i = f, f_e = 0.52": lambda r: r["f_e"] == 0.52,
                "f_i = 0.52, f_e = f": lambda r: r["f_i"] == 0.52}
        recs = []
        for name, keep in cuts.items():
            for r in filter(keep, rows):
                f = r["f_i"] if name != "f_i = 0.52, f_e = f" else r["f_e"]
                recs += [{"f": f, "quantity": "cp", "y": 100.0 * (r["cp_tilde_r02"] / ref - 1.0), "series": name,
                          "source": "exact Hertz, r02"},
                         {"f": f, "quantity": "cp", "y": 100.0 * (r["cp_tilde_axisforge"] / ref - 1.0), "series": name,
                          "source": "AxisForge"}]
        return [plot(fam, out, "F10", plots.load_zone_sweep,
            recs, fig_dir, variant=f"conformity_{fam.name}_{lv}", x="f", x_label=r"groove conformity $f = r / D_w$",
            panels={"cp": r"$\tilde c_p / \tilde c_p(0.52, 0.52) - 1$ [%]"}, limits={"cp": 0.0}, x_marks={"AxisForge family": 0.52},
            caption=f"N3, analytical: gamma = {g:.4f} (6210-like); lines exact Hertz (r02), markers AxisForge Eq. (11); "
                    "f moves a case along\nthe master curve eps(s_hat) through cp (delta*), it does not change the curve "
                    "(D2); not run in AxisForge (family fixes f = 0.52)")]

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
        rows = [criterion(study, self.name, "C6f", "AxisForge cp (Eq. (11)) = exact Hertz (r02) over f_i, f_e 0.51-0.54 "
                          "and gamma", c6 <= TOL_C6, f"max |cp/cp_r02 - 1| = {c6:.2e} over {len(table)} (gamma, f_i, f_e)"),
                criterion(study, self.name, "R9", "cp_tilde(f_i, f_e) / cp_tilde(0.52, 0.52) - 1 (r02), f 0.51-0.54", None,
                          f"from {min(span):+.1%} to {max(span):+.1%}; master curve unchanged (D2), N3 not run "
                          "(the AxisForge family fixes f = 0.52)")]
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
    N2_COVERAGE = (("Z", "n2_Z_band"), ("s_hat", "n2_s_hat"))   # R14: N1 key, N2 grid
    ABBR = "dg"
    FIGURES = {"N0": {"F0": "ring_displacement", "F1": "load_field", "F2": "element_loads", "F3": "jr_curve"},
               "N1": {"F4a": "master", "F4b": "limits", "F5": "jr_curve", "F6": "cp_gamma"},
               "N2": {"F7": "phase", "F8": "band", "F9": "st5"}, "N3": {"F10": "conformity"}}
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
        """F0-F3 (N0), F4a, F4b, F5, F6 (N1), F7-F9 (N2): records in, PNG out through ``studies/outputs``; F3 and F5
        with the shared builder ``outputs.jr_curve``. Every AxisForge point is at phase 0 (review F1.1)."""
        return {"N0": _figures_n0, "N1": _figures_n1, "N2": _figures_n2}[level](self, level, run, Path(fig_dir))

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

    def case_indicators(self, level: str, case: dict) -> dict:
        """``band_half_width``: half-width over the phase of the N2b band (1-DOF ring, ``n2_phases`` phases) at the
        case's ``Z`` and ``eps`` (every level: 11 load-free ring evaluations per case)."""
        phases = self.inputs.n2_phases
        d = [self.dev_at(case["epsilon"], int(case["Z"]), i / (phases - 1)) for i in range(phases)]
        ok = [x for x in d if math.isfinite(x)]
        return {"band_half_width": 0.5 * (max(ok) - min(ok)) if ok else math.nan}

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
                        "outside": max(min(ok) - r1, r1 - max(ok), 0.0), "phase0_err": abs(r1 - d[0]),
                        "half_width": 0.5 * (max(ok) - min(ok))})
        return out

    def n2_records(self, sweep, band, limits, af) -> tuple[dict, list]:
        """The ball N2 tables and rows: R3 phase of the largest ``St`` (both rings); R4 1-DOF against 2-DOF ring;
        R5 the ``N_zone`` limits (2, 5, 10 %)."""
        pmax = self.n2_phase_of_max(sweep)
        rows = []

        def add(cid, what, ok, detail):
            rows.append(criterion(self, "N2", cid, what, ok, detail))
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



# ------------------------------------------------------------------------------------------- figures
def _figures_n0(fam, lv, out, fig_dir):
    """F0 ring displacement, F1 load field, F2 polar element loads (base load), F3 J_r(eps) by F_r."""
    cases, elements = out.cases, out.elements
    N0_FIGURE_FR_N, N0_FIGURE_S_UM = fam.inputs.n0_figure_Fr_N, fam.inputs.n0_figure_s_um
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in cases if "epsilon" in c]
    pick = {c["s_um"]: c for c in ok if c["Fr_N"] == N0_FIGURE_FR_N and c["s_um"] in N0_FIGURE_S_UM}
    s_lo, s_mid, _ = N0_FIGURE_S_UM
    c = pick[s_mid]
    name = f"{c['envelope']}-like, Z = {c['Z']}, F_r = {c['Fr_N'] / 1e3:g} kN"
    figs.append(plot(fam, out, "F0", plots.ring_displacement, {"s_um": c["s_um"], "delta_r_um": c["delta_r_um"],
                                         "psi_l_deg": c["psi_l_deg"]}, fig_dir, variant=tag,
                                        caption=f"{name}, AxisForge"))
    recs = []
    for s in (s_lo, s_mid):
        c, panel = pick[s], f"s = {s:.0f} um"
        recs += [{"panel": panel, "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
                 for e in elements if e["Fr_N"] == N0_FIGURE_FR_N and e["s_um"] == s]
        for p in np.linspace(-c["psi_l_deg"], c["psi_l_deg"], 61):
            q = c["Q_max_N"] * max(0.0, 1.0 - (1.0 - math.cos(math.radians(p))) / (2.0 * c["epsilon"])) ** fam.n
            recs.append({"panel": panel, "source": "r03 Eq. 7.15", "phi_deg": float(p), "Q_N": q})
        recs.append({"panel": panel, "source": "meta", "epsilon": c["epsilon"], "psi_l_deg": c["psi_l_deg"],
                     "Q_max_N": c["Q_max_N"], "s_um": s})
    figs.append(plot(fam, out, "F1", plots.load_field, recs, fig_dir, variant=tag,
                                 caption=f"{name}; balls AxisForge (phase 0), field Harris Eq. 7.15"))
    recs = [{"series": f"s = {e['s_um']:.0f} um", "source": "AxisForge", "phi_deg": e["phi_deg"], "Q_N": e["Q_N"]}
            for e in elements if e["Fr_N"] == N0_FIGURE_FR_N and e["s_um"] in pick]
    figs.append(plot(fam, out, "F2", plots.element_loads, recs, fig_dir, polar=True, marks_deg=(0.0,), connect=False,
                                    theta_zero="S", variant=f"clearance_{tag}",
                                    caption=f"{name}; phi local, 0 on the load line (down, as F1; R-003), "
                                            "counter-clockwise; dash-dot: F_r; one marker per ball"))
    figs.append(jr_curve(fam, out, "F3", fig_dir, jr_points_by_load(out), [(fam.n, f"Eq. 7.20, n = {fam.n:g}")],
                         caption=f"{fam.name} {lv}: each point one AxisForge run (one s, one F_r, phase 0); "
                                 "Harris Eq. 7.22"))
    return figs


def _master_line(n: float, eps_lo: float = 0.005) -> list[dict]:
    """The continuous master curve of D2 on ``eps`` in [eps_lo, 0.499] (zero clearance excluded: log axis):
    ``eps``, ``St / 5`` and, per point, ``s_hat`` and ``St = 1 / J_r``."""
    out = []
    for e in np.linspace(eps_lo, 0.499, 300):
        sh, st = s_hat_master(float(e), n=n), 1.0 / sjovall_integrals(float(e), n=n)["J_r"]
        out.append({"s_hat": sh, "quantity": "epsilon", "y": float(e), "series": "master curve D2",
                    "source": "r03 Eq. 7.20", "St": st})
        out.append({"s_hat": sh, "quantity": "St5", "y": st / 5.0, "series": "master curve D2",
                    "source": "r03 Eq. 7.20", "St": st})
    return out


def _cp_lines(gammas, inputs) -> list[dict]:
    """``cp_tilde(gamma)`` of AxisForge (ISO/TS 16281 Eq. (11), ``PointContactStiffness``) and of exact Hertz (r02,
    ``cp_hertz``); ``D_w = 1`` mm, ``r_i``, ``r_e`` of the AxisForge family, steel of the inputs."""
    E_MPA, NU, E_STAR = inputs.E_MPa, inputs.nu, inputs.E_STAR
    recs = []
    for g in gammas:
        k = PointContactStiffness(1.0, 1.0 / g, g, DeepGrooveBallFamily.RI_OVER_DW, DeepGrooveBallFamily.RE_OVER_DW, 0.0, E_MPA, E_MPA, NU, NU)
        recs.append({"gamma": g, "cp_tilde": k.cp / E_STAR, "source": "AxisForge c_p, ISO/TS 16281 Eq. (11)"})
        recs.append({"gamma": g, "cp_tilde": cp_hertz(1.0, float(g), DeepGrooveBallFamily.RI_OVER_DW, DeepGrooveBallFamily.RE_OVER_DW, E_MPA, NU) / E_STAR,
                     "source": "exact Hertz, r02"})
    return recs


def _figures_n1(fam, lv, out, fig_dir):
    """F4a master curve and residual by Z; F4b St / 5 and the plane (s_hat, k) with the rule boundaries;
    F5 J_r(eps) by Z; F6 cp_tilde(gamma), relative."""
    tag, figs = f"{fam.name}_{lv}", []
    ok = [c for c in out.cases if "epsilon" in c and math.isfinite(c["epsilon"])]
    pos = [c for c in ok if c["s_hat"] > 0.0]                       # s = 0 (eps = 0.5) has no place on a log axis
    resid = {k["case_id"]: k["R2_eps_minus_master"] for k in out.judge if k.get("judged")}
    by_z = plots.sequential_colours([c["Z"] for c in ok], fmt=lambda z: f"Z = {z}")
    line = _master_line(fam.n)
    xlim = (0.8 * min(c["s_hat"] for c in pos), 1.25 * max(c["s_hat"] for c in pos))
    sh5 = s_hat_at_st(5.0, fam.n)
    # F4a: eps(s_hat) by Z and the residual to the continuous curve
    recs = [r for r in line if r["quantity"] == "epsilon"]
    for c in sorted(pos, key=lambda c: c["Z"]):
        recs += [{"s_hat": c["s_hat"], "quantity": "epsilon", "y": c["epsilon"], "series": f"Z = {c['Z']}",
                  "source": "AxisForge"},
                 {"s_hat": c["s_hat"], "quantity": "resid", "y": resid[c["case_id"]], "series": f"Z = {c['Z']}",
                  "source": "AxisForge"}]
    figs.append(plot(fam, out, "F4a", plots.load_zone_sweep,
        recs, fig_dir, variant=f"master_{tag}", log_x=True, x_lim=xlim, x="s_hat",
        x_label=r"$\hat s = (s/2)/\delta^*$", y_lim={"epsilon": (0.0, 0.62)}, limits={"epsilon": 0.5, "resid": 0.0},
        panels={"epsilon": r"$\varepsilon$", "resid": r"$\varepsilon - \varepsilon_{cont}(\hat s)$"},
        colours=by_z, markersize=2.0,
        caption=f"(a) {fam.name} {lv}: all {len(pos)} runs with s > 0 ({len(ok) - len(pos)} more at s = 0), "
                r"by Z, phase 0; line $\hat s^{-n} = (2\varepsilon/(1-2\varepsilon))^n J_r$ (D2)"))
    # F4b: St / 5 against s_hat (A1), and the plane (s_hat, k) with A1, A2, A4
    c_over_c0 = [c["C_iso281_N"] / c["C0_N"] for c in ok]
    recs = [r for r in line if r["quantity"] == "St5"]
    recs += [{"s_hat": r["s_hat"], "quantity": "k", "y": 1.0 / r["St"], "series": "A4 boundary k St = 5",
              "source": "r03 Eq. 7.20"} for r in line if r["quantity"] == "St5"]
    def combo(c):
        return f"fires {c['rules_failed'].replace(';', '+')}" if c["rules_failed"] else "no rule fires"
    pos_sorted = sorted(pos, key=lambda c: (c["rules_failed"].count(";"), c["rules_failed"]))
    for c in pos_sorted:
        recs += [{"s_hat": c["s_hat"], "quantity": "St5", "y": c["St_over_5"], "series": combo(c),
                  "source": "AxisForge"},
                 {"s_hat": c["s_hat"], "quantity": "k", "y": c["k"], "series": combo(c), "source": "AxisForge"}]
    by_rules = {"master curve D2": "k", "A4 boundary k St = 5": "k",
                **plots.categorical_colours(combo(c) for c in pos_sorted)}
    st5_max = max(c["St_over_5"] for c in pos)
    figs.append(plot(fam, out, "F4b", plots.load_zone_sweep,
        recs, fig_dir, variant=f"limits_{tag}", log_x=True, x_lim=xlim, x="s_hat",
        x_label=r"$\hat s = (s/2)/\delta^*$", log_y=("k",), limits={"St5": 1.0}, markersize=2.0,
        y_lim={"St5": (0.8, 1.1 * st5_max)}, colours=by_rules,
        x_marks={rf"A1: $\hat s$ = {sh5:.2f}": sh5},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, 1.1 * st5_max)},
                 "k": {f"A2: k < 0.01 C/C0 ({min(c_over_c0):.2f}-{max(c_over_c0):.2f})":
                       (0.01 * min(c_over_c0), 0.01 * max(c_over_c0))}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$", "k": r"$k = F_r / C_0$"},
        caption=f"(b) {fam.name} {lv}: {len(pos)} runs (s > 0, phase 0) by all fired rules. A1: St = 5 on the\n"
                "continuous curve; A2: band over C/C0; A4: line k = 5 / St; N_zone is an indicator (report), not a rule"))
    pts = [{"epsilon": c["epsilon"], "quantity": "J_r", "y": c["J_r"], "series": f"Z = {c['Z']}",
            "source": "AxisForge"} for c in sorted(ok, key=lambda c: c["Z"])]
    figs.append(jr_curve(fam, out, "F5", fig_dir, pts, [(fam.n, f"Eq. 7.20, n = {fam.n:g}")], colours=by_z,
                         markersize=2.0, caption=f"{fam.name} {lv}: series by ball count Z (phase 0: a ball on the "
                                                 "load line); line Harris Eq. 7.20; plateaus 1/Z: one ball loaded"))
    pts = {(c["envelope"], c["Dw_mm"], c["Z"], c["gamma_af"]): c for c in ok}
    mean = float(np.mean([c["cp_tilde"] for c in pts.values()]))
    gs = [c["gamma_af"] for c in pts.values()]
    recs = [{"gamma": c["gamma_af"], "quantity": "cp", "y": 100.0 * (c["cp_tilde"] / mean - 1.0),
             "series": c["envelope"], "source": "AxisForge"} for c in pts.values()]
    recs += [{"gamma": r["gamma"], "quantity": "cp", "y": 100.0 * (r["cp_tilde"] / mean - 1.0), "series": r["source"],
              "source": "fine gamma grid"} for r in _cp_lines(np.linspace(min(gs), max(gs), 40), fam.inputs)]
    figs.append(plot(fam, out, "F6", plots.load_zone_sweep, recs, fig_dir, x="gamma",
                                      x_label=r"$\gamma = D_w \cos\alpha_0 / D_{pw}$",
                                      panels={"cp": r"$\tilde c_p / \overline{\tilde c_p} - 1$ [%]"},
                                      variant=f"cp_gamma_{tag}",
                                      caption=f"{fam.name} {lv}: one point per geometry and clearance; "
                                              rf"$\tilde c_p = c_p/(E^* D_w^{{1/2}})$, mean {mean:.4f}; f = 0.52; "
                                              "the spread along gamma within one envelope is the clearance, "
                                              r"through AxisForge's $\cos\alpha_0$ (free contact angle)"))
    return figs


def _figures_n2(fam, lv, out, fig_dir):
    """F7 St(s_hat) over the phase by Z (2-DOF ring) and the 1-DOF error; F8 J_r,disc / J_r,cont - 1 against N_zone,
    band over the phase by Z, AxisForge N1 points; F9 St / 5 on s_hat with the N2c AxisForge cases."""
    tag, figs, t = f"{fam.name}_{lv}", [], out.tables
    sweep, bnd, af, lims = t["s001_N2a_phase"], t["s001_N2b_band"], t["s001_N2b_axisforge"], t["s001_N2b_limits"]
    cont = "continuous Eq. 7.20"
    zs = sorted({r["Z"] for r in sweep})
    by_z = {cont: "k", **plots.sequential_colours(zs, fmt=lambda z: f"Z = {z}")}
    recs = []
    for Z in zs:
        for sh in sorted({r["s_hat"] for r in sweep}):
            rows = [r for r in sweep if r["Z"] == Z and r["s_hat"] == sh]
            for src, f in (("max over phase", max), ("min over phase", min)):
                recs.append({"s_hat": sh, "quantity": "St", "y": f(r["St_2dof"] for r in rows), "series": f"Z = {Z}",
                             "source": src})
            recs.append({"s_hat": sh, "quantity": "err", "series": f"Z = {Z}", "source": "max over phase",
                         "y": 100.0 * max(abs(r["St"] / r["St_2dof"] - 1.0) for r in rows)})
    line = [r for r in _master_line(fam.n, eps_lo=0.02) if r["quantity"] == "St5"]
    recs = [{"s_hat": r["s_hat"], "quantity": "St", "y": r["St"], "series": cont, "source": "r03"} for r in line] + recs
    figs.append(plot(fam, out, "F7", plots.load_zone_sweep,
        recs, fig_dir, variant=f"phase_{tag}", x="s_hat", x_label=r"$\hat s = (s/2)/\delta^*$",
        log_x=True, colours=by_z, x_lim=(min(r["s_hat"] for r in sweep), max(r["s_hat"] for r in sweep)),
        y_lim={"St": (3.0, 1.05 * max(r["St_2dof"] for r in sweep))},
        panels={"St": r"$St = Z Q_{max} / F_r$ (2-DOF ring)", "err": r"$|St_{1DOF}/St_{2DOF} - 1|$ [%]"},
        caption=f"N2a, r03: ball set rotated by psi_0 in [0, pi/Z] ({len(sweep) // len(zs) // len({r['s_hat'] for r in sweep})}"
                " phases); dashed max (phase 0), dotted min over the phase;\nlower: error of the 1-DOF ring "
                "(displacement along the load line, D1 H6) off the symmetric phases"))
    zb = (6, 9, 12, 20, 30)                         # drawn; the limits use every Z of the band (N2_Z_BAND)
    by_zb = {"AxisForge N1 (phase 0)": "0.5", **plots.sequential_colours(zb, fmt=lambda z: f"Z = {z}")}
    recs = [{"N_zone": a["N_zone"], "quantity": "dev", "y": 100.0 * a["R1"], "series": "AxisForge N1 (phase 0)",
             "source": "AxisForge"} for a in af]
    for r in (r for r in bnd if r["Z"] in zb):
        recs += [{"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r["dev_max"], "series": f"Z = {r['Z']}",
                  "source": "max over phase"},
                 {"N_zone": r["N_zone"], "quantity": "dev", "y": 100.0 * r["dev_min"], "series": f"Z = {r['Z']}",
                  "source": "min over phase"}]
    figs.append(plot(fam, out, "F8", plots.load_zone_sweep,
        recs, fig_dir, variant=f"band_{tag}", x="N_zone", x_label=r"$N_{zone} = Z \psi_l / \pi$",
        colours=by_zb, markersize=1.5, y_lim={"dev": (-30.0, 30.0)}, limits={"dev": 0.0},
        x_marks={f"{r['tol']:.0%}: {r['N_zone_limit']:.2f}": r["N_zone_limit"] for r in lims
                 if math.isfinite(r["N_zone_limit"])},
        panels={"dev": r"$J_{r,disc} / J_{r,cont} - 1$ [%]"},
        caption=f"N2b, r03 1-DOF ring at fixed eps, band over the phase, Z {', '.join(map(str, zb))} ({len(zb)} of the "
                f"{len({r['Z'] for r in bnd})} Z values; dashed max, dotted min);\ngrey: {len(af)} AxisForge N1 runs "
                "(phase 0); vertical: N_zone above which every phase and Z stays within the tolerance"))
    st5 = [r for r in line]
    recs = [{"s_hat": r["s_hat"], "quantity": "St5", "y": r["y"], "series": cont, "source": "r03"} for r in st5]
    for sh in sorted({r["s_hat"] for r in sweep}):
        rows = [r for r in sweep if r["s_hat"] == sh]
        for src, f in (("max over phase and Z", max), ("min over phase and Z", min)):
            recs.append({"s_hat": sh, "quantity": "St5", "y": f(r["St_2dof"] for r in rows) / 5.0,
                         "series": "r03, Z 6-12", "source": src})
    cases = [c for c in out.cases if c.get("s_hat", 0.0) > 0.0]
    envs = list(dict.fromkeys(c["envelope"] for c in cases))
    recs += [{"s_hat": c["s_hat"], "quantity": "St5", "y": c["St_over_5"], "series": c["envelope"],
              "source": "AxisForge"} for c in cases]
    top = max(r["y"] for r in recs if r["quantity"] == "St5" and r["s_hat"] <= max(c["s_hat"] for c in cases))
    figs.append(plot(fam, out, "F9", plots.load_zone_sweep,
        recs, fig_dir, variant=f"st5_{tag}", x="s_hat", x_label=r"$\hat s = (s/2)/\delta^*$",
        log_x=True, limits={"St5": 1.0}, colours={cont: "k", "r03, Z 6-12": "0.4"},
        x_lim=(0.8 * min(c["s_hat"] for c in cases), 1.25 * max(c["s_hat"] for c in cases)),
        y_lim={"St5": (0.75, 1.05 * top)},
        y_spans={"St5": {"1-1.1": (1.0, 1.1), "1.1-1.25": (1.1, 1.25), "> 1.25": (1.25, 1.05 * top)}},
        panels={"St5": r"$St/5 = Z Q_{max} / (5 F_r)$"},
        caption=f"N2c: {len(cases)} AxisForge runs (phase 0), {len(envs)} envelopes (ASSUMED Z, D_w), clearance "
                "groups C2-C5 at both limits,\nP/C 0.02-0.2; grey: r03 range over phase and Z 6-12 (2-DOF)"))
    return figs



if __name__ == "__main__":       # python -m studies.s000_axisforge.s001_radial_load_distribution.deep_groove.study
    DeepGrooveStudy.main(prog="deep_groove.study")
