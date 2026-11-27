"""The frame of s001: the inputs of a family, the family study, its levels and what a level run produces.

- ``FamilyInputs`` (frozen dataclass, data only): the shared fields; each family subclasses it
  (``deep_groove.inputs.DeepGrooveInputs``, ``cylindrical_roller.inputs.CylindricalRollerInputs``).
- ``FamilyStudy`` (ABC): the common flow of a family (run, record, the domain); its physics are hooks.
- ``Level`` (ABC): the template of a level run (``study_levels``: N0, N1, N2; a family-only level lives in the
  family's ``study.py``).
- ``LevelRun`` (dataclass): what one level produced, in memory.
Imports go ``_base -> evaluation, outputs``, never back (type names under ``TYPE_CHECKING``).
"""
from __future__ import annotations

import json
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
from axisforge.core.machine_elements.bearings import ContactAnalysis

from . import evaluation, outputs
from .evaluation import RATING_SOURCES


@dataclass(frozen=True)
class FamilyInputs:
    """What s001 takes as input for one bearing family, shared fields (a family subclass adds its own).

    Data only, frozen, defaults = the run of the README, so ``DeepGrooveInputs()`` reproduces it; another study
    passes a changed copy (``dataclasses.replace``). Containers are tuples; the tables (``envelopes``,
    ``clearance``, ``catalogue_C_C0_kN``, ``tol``) are tuples of pairs, read as dicts by the study. Validated at
    construction (:meth:`__post_init__`); rebuilt from a recorded run by :meth:`from_json`.
    Units: mm, N, MPa; clearances um.
    """
    levels: tuple[str, ...] = ()      # the levels to run; the subclass default is every level of the family
    E_MPa: float = 210_000.0          # ASSUMED: steel of the study, rolling element and both raceways
    nu: float = 0.3
    s_um: tuple = tuple(10 * k for k in range(13))   # uniform clearance grid of N0 [um], 0..120
    # ASSUMED, from practice (review F3.1): load classes k = F_r / C0 (C0 of C0_source); P / C about 0.02-0.25 is k
    # about 0.03-0.4. 0.005 (below: minimum load, A2) and 1.5 (above: static overload, A4) are the demonstrations
    # outside that range.
    k_classes: tuple = (0.005, 0.03, 0.06, 0.1, 0.2, 0.4, 1.5)
    C_source: str = "study"           # declared source of C and C0 (evaluation.Ratings; D-0043), never switched
    C0_source: str = "study"
    # AxisForge solver tolerance per level (absent: AxisForge's default 1e-6). 1e-8: the C2 case of the run of
    # f63d1f1 missed 1e-6 F_r by 0.3 % with the default (R-1021)
    tol: tuple = (("N1", 1e-8), ("N2", 1e-8))
    n2_phases: int = 11               # psi_0 = i/(n2_phases - 1) * pi / Z, i = 0..10 (0 and pi/Z symmetric)
    n2_tolerances: tuple = (0.02, 0.05, 0.10)   # |J_r,disc / J_r,cont - 1| of the N_zone limits (R5)
    n2_P_over_C: tuple = (0.02, 0.05, 0.1, 0.2)  # ASSUMED (review F3.1 range): P = F_r (pure radial), C of ISO 281
    envelopes: tuple = ()             # ((designation, (d, D, B)), ...) [mm]
    clearance: tuple = ()             # ((bore over, bore incl, ((group, (min, max)), ...)), ...) [mm, um]
    catalogue_C_C0_kN: tuple = ()     # ((designation, (C, C0)), ...) [kN], comparison only

    def __post_init__(self):
        known = type(self).__dataclass_fields__["levels"].default
        bad = [lv for lv in self.levels if lv not in known]
        if bad or not self.levels:
            raise ValueError(f"{type(self).__name__}: levels {self.levels} not among {known}")
        for src in (self.C_source, self.C0_source):
            if src not in RATING_SOURCES:
                raise ValueError(f"{type(self).__name__}: rating source {src!r} not in {RATING_SOURCES}")
        if self.C0_source == "axisforge":
            raise ValueError(f"{type(self).__name__}: C0 from 'axisforge' does not exist (ISO 76 not in AxisForge, "
                             "OPEN R5-40)")
        if min(self.s_um) < 0 or min(self.k_classes) <= 0 or min(self.n2_P_over_C) <= 0 or self.n2_phases < 2:
            raise ValueError(f"{type(self).__name__}: s_um >= 0, k_classes > 0, n2_P_over_C > 0, n2_phases >= 2")

    @property
    def E_STAR(self) -> float:
        """Johnson's contact modulus ``E* = 1 / ((1 - nu1^2)/E1 + (1 - nu2^2)/E2)`` [MPa] of the study steel
        (Johnson 1985, ch. 4), NOT Hamrock's ``E' = 2 E*``; ``Lambda = F_r / (Z E* Dw^2)`` and
        ``cp_tilde = cp / (E* Dw^0.5)`` use it (README section 5)."""
        return 1.0 / (2.0 * (1.0 - self.nu**2) / self.E_MPa)

    @classmethod
    def from_json(cls, source):
        """The inputs of a recorded run: ``source`` a path to a provenance JSON (its ``inputs`` key) or to a JSON
        of ``dataclasses.asdict``, or that dict itself. JSON lists become tuples again."""
        data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8"))
        data = data.get("inputs", data)

        def tup(x):
            return tuple(tup(v) for v in x) if isinstance(x, (list, tuple)) else x
        return cls(**{k: tup(v) for k, v in data.items()})


@dataclass
class LevelRun:
    """What one level of one family produced, in memory: the records, the analyses and where they were written.

    ``cases`` (one record per distinct case, solved or with ``error``), ``elements`` (one per rolling element),
    ``judge`` (the r03 / r02 fields of every case), ``criteria`` (rows ``family, level, id, what, verdict,
    detail``), ``findings`` (one per fired rule), ``tables`` (the level's analysis tables, ``{name: records}``),
    ``provenance`` (what ``outputs.write_level`` recorded), ``dependencies`` (per level of ``needs``: written or
    in memory, commit, inputs hash), ``figures`` (one row per figure: id, file, plot model, variant, caption),
    ``dir`` (the level folder, ``None`` if not written), ``seconds_cases`` (generation, solves, judge, criteria,
    analyses).
    """
    family: str
    level: str
    cases: list = field(default_factory=list)
    elements: list = field(default_factory=list)
    judge: list = field(default_factory=list)
    criteria: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    dependencies: dict = field(default_factory=dict)
    figures: list = field(default_factory=list)
    dir: Path | None = None
    seconds_cases: float = 0.0


class Level(ABC):
    """One level of a family study: the template of its run (README section 1, the levels).

    :meth:`run` is common to every level: for each case of :meth:`cases` it rates (``study.ratings``), solves
    (``study.solve``), records (``study.record``), checks the rules (``study.rules``) and judges
    (``evaluation.judge``); then the criteria (``evaluation.criteria``), the level's own analyses
    (:meth:`analyses`) and the family's (``study.analyses``). A level never tests the family: what differs is a
    hook of the family study. ``needs``: the levels whose data (``LevelRun``) this level reads, run first (in
    memory, not written, when not requested). ``validated_by``: the levels whose verdict at the same commits the
    report states (read from their folder, never run). ``AXISFORGE_CASES = False``: an analytical level (no case,
    no case CSV, no S0).
    """
    name: ClassVar[str]
    needs: ClassVar[tuple[str, ...]] = ()
    validated_by: ClassVar[tuple[str, ...]] = ()
    AXISFORGE_CASES: ClassVar[bool] = True

    @abstractmethod
    def cases(self, study: "FamilyStudy") -> list[dict]:
        """``[{"bearing": Bearing (unsolved), "Fr_N": float, "tags": dict, ...}, ...]``; a level that computes a
        declared rating once per bearing passes it as ``C_declared_N`` / ``C0_declared_N``."""

    def analyses(self, study: "FamilyStudy", run: LevelRun, data: dict) -> tuple[dict, list]:
        """The level's analyses beside its cases: ``({table name: records}, criteria rows)``; none by default."""
        return {}, []

    def figures(self, study: "FamilyStudy", run: LevelRun, fig_dir: Path) -> list[Path]:
        """The figures of the level: the family's (``study.figures``, which uses the shared builders of
        ``outputs``)."""
        return study.figures(self.name, run, fig_dir)

    def run(self, study: "FamilyStudy", data: dict) -> LevelRun:
        """Solve, record, rate, judge and check every case; criteria and analyses. A rating source that gives no
        value raises (``Ratings.rating``); a solver error is recorded in the case (``error``), not judged."""
        t0 = time.perf_counter()
        run = LevelRun(study.name, self.name)
        tol = study.tol(self.name)
        for i, c in enumerate(self.cases(study)):
            bearing, Fr, tags = c["bearing"], c["Fr_N"], c["tags"]
            cid = f"{study.name}/{self.name}/{i:04d}"
            rated = study.ratings.case_fields(bearing, c, cid)
            try:
                result = study.solve(bearing, Fr, tol=tol)
            except Exception as exc:                                  # noqa: BLE001 -- recorded, not hidden
                run.cases.append({"case_id": cid, **tags, "family": study.name,
                                  "s_um": round(1e3 * float(bearing.s), 3), "Fr_N": Fr, **rated,
                                  "error": f"{type(exc).__name__}: {exc}"})
                run.judge.append({"case_id": cid, "family": study.name, "level": self.name,
                                  "s_um": run.cases[-1]["s_um"], "Fr_N": Fr, "judged": False})
                continue
            case, rows = study.record(bearing, result, Fr, tags)
            # k: the level's class when it set F_r = k C0 (same C0 as the record, Ratings.case_fields), else F_r / C0
            case = {"case_id": cid, **case, **rated, "k": tags.get("k", Fr / rated["C0_N"])}
            run.findings += study.rules.apply(case, cid)
            case.update(study.rules.indicators(case, rows, study.n))
            case.update(study.case_indicators(self.name, case))
            run.cases.append(case)
            run.elements += rows
            run.judge.append({"case_id": cid, **evaluation.judge(study, bearing, case, rows)})
        if self.AXISFORGE_CASES:
            run.criteria = evaluation.criteria(study, self.name, run.cases, run.judge)
        for tables, rows in (self.analyses(study, run, data), study.analyses(self.name, run)):
            run.tables.update(tables)
            run.criteria += rows
        run.seconds_cases = time.perf_counter() - t0
        return run


class FamilyStudy(ABC):
    """s001 for one bearing family: its inputs, its levels and the hooks the generic levels call.

    The concrete methods hold what both families share (:meth:`run`, :meth:`record`, :meth:`geometries`,
    :meth:`clearances`, ...); what is physics of the family is a hook (``@abstractmethod``): the solver call,
    the bearing builder, the Z rule, the groups of the derivation, the family part of the judge and the N2
    procedures. Units: AxisForge mm, N, rad inside; um and degrees only in the records.

    ``run(results_dir)`` runs the levels of ``inputs.levels`` in the order of ``LEVELS`` and writes each level
    folder under ``results_dir/<family>/<level>/`` (no default: another study passes its own folder); a level in
    ``needs`` that is not requested runs first in memory, without figures, and is not written (an earlier full
    folder of it is never replaced by a partial one). ``main(argv)`` is the command line of one family.
    """
    name: ClassVar[str]
    kind: ClassVar[str]                       # "ball" / "roller"
    n: ClassVar[float]                        # Harris 2007 vol. 1 Eq. 7.4 (balls 3/2), Eq. 7.9 (rollers 10/9)
    INPUTS: ClassVar[type[FamilyInputs]]
    LEVELS: ClassVar[tuple[type[Level], ...]]
    QUESTIONS: ClassVar[dict[str, str]]
    FIGURES: ClassVar[dict[str, dict[str, str]]]  # {level: {figure id: short name}} (README section 7)
    ABBR: ClassVar[str]                       # short family tag of the figure names ("dg", "cr")
    N2_COVERAGE: ClassVar[tuple]              # ((N1 record key, N2 inputs grid), ...) of criterion R14
    GEOMETRY_GRID: ClassVar[tuple[str, str]]  # inputs fields of N1: section fraction of D_w, parameter of the Z rule
    JR_N_ALT: ClassVar[float | None] = None   # a second continuous J_r recorded by the judge at this exponent
    # texts of the common criteria that differ by family (evaluation.criteria)
    C1_WHAT: ClassVar[str]
    C3_WHAT: ClassVar[str]
    C3_DETAIL: ClassVar[str]                  # format with c3, c3_power
    C4_NOTE: ClassVar[str]
    B1_WHAT: ClassVar[str]                    # texts of criterion B1 (study_levels.N2)
    B1_DETAIL: ClassVar[str]                  # format with n, outside, p0

    def __init__(self, inputs: FamilyInputs | None = None):
        self.inputs = inputs if inputs is not None else self.INPUTS()
        self.envelopes = dict(self.inputs.envelopes)
        self.catalogue = dict(self.inputs.catalogue_C_C0_kN)
        self.ratings = evaluation.Ratings(self.kind, self.inputs.C_source, self.inputs.C0_source)
        self.rules = evaluation.Rules(self.kind)
        self.steel = dict(contact=ContactAnalysis.ISO16281, e1=self.inputs.E_MPa, e2=self.inputs.E_MPa,
                          nu1=self.inputs.nu, nu2=self.inputs.nu)

    # ------------------------------------------------------------------------------- run
    def run(self, results_dir, *, draw: bool = True) -> dict[str, LevelRun]:
        """Run and write every level of ``inputs.levels`` (order of ``LEVELS``); ``{level: LevelRun}`` of the
        requested levels. A dependency (``needs``) not requested runs first in memory and is not written."""
        by_name = {cls.name: cls for cls in self.LEVELS}
        data: dict[str, LevelRun] = {}
        out: dict[str, LevelRun] = {}
        for cls in self.LEVELS:
            if cls.name not in self.inputs.levels:
                continue
            level = cls()
            for need in level.needs:
                if need not in data:                      # in memory: no figures, no folder
                    data[need] = by_name[need]().run(self, data)
            t0 = time.perf_counter()
            run = level.run(self, data)
            run.dependencies = {need: outputs.dependency(self, data[need]) for need in level.needs}
            outputs.write_level(self, level, run, Path(results_dir), draw=draw, t0=t0)
            data[level.name] = out[level.name] = run
        return out

    @classmethod
    def main(cls, argv=None, *, prog: str | None = None) -> dict[str, LevelRun]:
        """Command line of one family: ``[--levels N1 N2] [--results DIR] [--export]`` (default: every level,
        the s001 ``results/``); writes the summary of the results folder and prints the criteria."""
        import argparse
        parser = argparse.ArgumentParser(prog=prog, description=f"s001 {cls.name} by level")
        cls.add_arguments(parser)
        args = parser.parse_args(argv)
        return cls.run_from_args(args)

    @classmethod
    def add_arguments(cls, parser) -> None:
        parser.add_argument("--levels", nargs="+", help="levels to run (default: every level of the family)")
        parser.add_argument("--results", default=str(outputs.RESULTS), help="results folder (default: s001 results/)")
        parser.add_argument("--export", action="store_true",
                            help="copy the level folders to <TESE_VAULT>/07_Data/studies/s001 (environment variable)")

    @classmethod
    def run_from_args(cls, args) -> dict[str, LevelRun]:
        """Run the family as the parsed command line says; print one line per level and the criteria."""
        import dataclasses

        from axisforge.outputs._format import format_table
        inputs = cls.INPUTS()
        levels = tuple(lv for lv in (args.levels or inputs.levels) if lv in inputs.levels)
        if not levels:
            return {}
        runs = cls(dataclasses.replace(inputs, levels=levels)).run(args.results)
        for lv, run in runs.items():
            solved = [c for c in run.cases if "error" not in c]
            print(f"{cls.name} {lv}: {len(run.cases)} cases, {len(solved)} solved, "
                  f"{sum(c['correct'] for c in solved)} with no rule, {run.provenance['seconds']['cases']:.1f} s cases, "
                  f"{run.provenance['seconds']['total']:.1f} s total")
            if args.export:
                print("exported to", outputs.export(cls.name, lv, args.results))
        print(format_table([(k, k, "s") for k in ("family", "level", "id", "verdict", "detail")],
                           [r for run in runs.values() for r in run.criteria]))
        print(outputs.write_summary(args.results))
        return runs

    def tol(self, level: str) -> float | None:
        """The AxisForge solver tolerance of ``level`` (``inputs.tol``; ``None``: AxisForge's default 1e-6)."""
        return dict(self.inputs.tol).get(level)

    # ------------------------------------------------------------------------------- one case
    @abstractmethod
    def solve(self, bearing, Fr_N: float, *, tol: float | None = None):
        """ISO/TS 16281 load distribution of ONE bearing alone, pure radial load ``Fr_N`` on the local
        ``phi = 0``, untilted rings (AxisForge ``solve_contact`` after its readiness check)."""

    @abstractmethod
    def bearing(self, geometry: dict, s_mm: float):
        """The unsolved AxisForge bearing of ``geometry`` (a dict of :meth:`geometries`) with the diametral
        clearance ``s_mm``."""

    @abstractmethod
    def groups(self, bearing, result, Fr_N: float) -> dict:
        """The family's fields of a case record: the groups of its derivation (D2 balls, D5 rollers)."""

    def record(self, bearing, result, Fr_N: float, tags: dict | None = None) -> tuple[dict, list[dict]]:
        """One case record and one record per rolling element; ``tags`` (the domain of the case) lead both.

        Case: the tags, then ``family``, ``s_um``, ``Fr_N``, ``Z``, ``delta_r_um``, ``delta_a_um``, ``Q_max_N``
        (the largest ACTUAL element load), ``n_load`` (elements with ``Q > 0``), ``epsilon`` (Harris Eq. 7.12,
        ``1/2 (1 - s / (2 delta_r))``), ``psi_l_deg`` (Eq. 7.13), ``N_zone = Z psi_l / pi`` (mean number of elements
        in the load zone, independent of the phase of the set), ``J_r`` (``F_r / (Z Q_max)``, Eq. 7.19),
        ``stribeck`` (``Z Q_max / F_r``), ``residual_N``, ``balanced``, ``ok``, ``n_eval`` (AxisForge's ``n_iter``:
        residual evaluations, not iterations), then the family's :meth:`groups` (NaN placeholders
        ``Q_line_N``, ``delta_star_mm``, ``s_hat``, ``cp_tilde`` for the families that do not have them).
        Elements: the tags, then ``family``, ``s_um``, ``Fr_N``, ``j``, ``phi_deg`` (local, 0 on the load line),
        ``Q_N``, ``alpha_deg``.
        """
        tags = tags or {}
        row = result.row      # single-row result; roller Q_j = sum of the lamina loads q_jk (solve_contact)
        Q = np.asarray(row.Q_j, dtype=float)
        s, dr, Z = float(bearing.s), float(result.delta_r), int(bearing.Z)
        eps = 0.5 * (1.0 - s / (2.0 * dr)) if dr > 0.0 else math.nan
        psi_l = math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * eps))) if dr > 0.0 else math.nan
        case = {**tags, "family": self.name, "s_um": round(1e3 * s, 3), "Fr_N": Fr_N, "Z": Z,
                "delta_r_um": 1e3 * dr, "delta_a_um": 1e3 * float(result.delta_a),
                "Q_max_N": float(Q.max()), "Q_line_N": math.nan, "n_load": int((Q > 0.0).sum()), "epsilon": eps,
                "psi_l_deg": math.degrees(psi_l), "N_zone": Z * psi_l / math.pi,
                "J_r": Fr_N / (Z * float(Q.max())), "stribeck": Z * float(Q.max()) / Fr_N,
                "residual_N": float(result.residual),
                "balanced": bool(float(result.residual) <= evaluation.BALANCE_RTOL * Fr_N),
                "ok": bool(result.ok), "n_eval": int(result.n_iter),
                "delta_star_mm": math.nan, "s_hat": math.nan, "cp_tilde": math.nan}
        case.update(self.groups(bearing, result, Fr_N))
        elements = [{**tags, "family": self.name, "s_um": case["s_um"], "Fr_N": Fr_N, "j": j,
                     "phi_deg": math.degrees(p), "Q_N": float(q), "alpha_deg": math.degrees(float(a))}
                    for j, (p, q, a) in enumerate(zip(row.phi_j, Q, row.alpha_j))]   # roller: alpha_j = alpha_0
        return case, elements

    # ------------------------------------------------------------------------------- the domain
    @staticmethod
    @abstractmethod
    def z_rule(Dw: float, Dpw: float, parameter: float) -> int:
        """The element count of a geometry from its parameter (``GEOMETRY_GRID[1]``)."""

    @abstractmethod
    def geometry(self, envelope: str, fraction: float, parameter: float) -> dict:
        """One geometry in ``envelope``: ``D_w = round(fraction (D - d)/2, 3)``, ``Z = z_rule(D_w, D_pw, parameter)``;
        a dict with ``envelope, d, Dw, Dpw, Z, label`` (and the family's own keys)."""

    @abstractmethod
    def case_tags(self, level: str, geometry: dict, s_um: float, Fr_N: float, **extra) -> dict:
        """The tags of one case (the domain it belongs to), in the column order of the records."""

    def n0_geometry(self) -> dict:
        """The one bearing of N0 (``inputs.n0_geometry``), labelled ``<envelope>-like``."""
        g = dict(self.inputs.n0_geometry)
        return {**g, "label": g.get("label", f"{g['envelope']}-like")}

    def geometries(self) -> list[dict]:
        """The N1 geometries: envelopes x section fractions x Z parameters (``GEOMETRY_GRID``), DISTINCT on
        ``(envelope, D_w, Z)``; a parameter that gives the same ``Z`` is joined in its tag (``"165;180"``)."""
        frac, par = self.GEOMETRY_GRID
        out: dict[tuple, dict] = {}
        for env in self.envelopes:
            for r in getattr(self.inputs, frac):
                for p in getattr(self.inputs, par):
                    g = self.geometry(env, r, p)
                    key = (env, g["Dw"], g["Z"])
                    if key in out:
                        out[key][par] += f";{p:g}"
                        continue
                    out[key] = {**g, frac: r, par: f"{p:g}"}
        return list(out.values())

    def n2_geometries(self) -> list[dict]:
        """N2c: one geometry per envelope at the inputs ``n2_<fraction>``, ``n2_<parameter>``."""
        frac, par = self.GEOMETRY_GRID
        return [self.geometry(env, getattr(self.inputs, f"n2_{frac}"), getattr(self.inputs, f"n2_{par}"))
                for env in self.envelopes]

    def clearance_groups(self, d_mm: float) -> dict[str, tuple[int, int]]:
        """ISO 5753-1 groups of the bore ``d_mm`` (row of ``inputs.clearance`` with over < d <= incl)."""
        return next(dict(g) for lo, hi, g in self.inputs.clearance if lo < d_mm <= hi)

    def clearances(self, geometry: dict) -> list[tuple[str, float]]:
        """The clearances of N1 for one geometry: every group of its bore at both limits, ``("CN max", s)``."""
        return [(f"{group} {bound}", s) for group, lim in self.clearance_groups(geometry["d"]).items()
                for bound, s in zip(("min", "max"), lim)]

    # ------------------------------------------------------------------------------- judge, analyses, figures
    @abstractmethod
    def judge_case(self, bearing, case: dict, Q, phi, common: dict) -> dict:
        """The family's judge fields of one case (``evaluation.judge``; ``common``: the shared fields so far)."""

    @abstractmethod
    def family_criteria(self, level: str, judged: list[dict], solved: list[dict]) -> tuple[list, list]:
        """The family's criteria rows: ``(rows before R1, rows after R1)`` (the order of the criteria table)."""

    def analyses(self, level: str, run: LevelRun) -> tuple[dict, list]:
        """The family's own analyses of a level: ``({table name: records}, criteria rows)``; none by default."""
        return {}, []

    def case_indicators(self, level: str, case: dict) -> dict:
        """The family's indicators of one solved case (after ``Rules.indicators``): the half-width of the N2b
        band at the case; none by default."""
        return {}

    @abstractmethod
    def figures(self, level: str, run: LevelRun, fig_dir: Path) -> list[Path]:
        """The figures of a level."""

    # N2 (study_levels.N2): the family procedures of N2a, N2b and B1
    @abstractmethod
    def n2_phase_sweep(self) -> list[dict]:
        """N2a records over the phase of the element set (r03)."""

    @abstractmethod
    def n2_band(self, sweep: list[dict]) -> list[dict]:
        """N2b records: the deviation over the phase against ``N_zone``."""

    @abstractmethod
    def n2_limits(self, band: list[dict], sweep: list[dict]) -> list[dict]:
        """The ``N_zone`` limits per tolerance (``inputs.n2_tolerances``)."""

    @abstractmethod
    def n2_axisforge_band(self, n1: LevelRun) -> list[dict]:
        """Criterion B1: every AxisForge N1 point (phase 0) against its band (``outside``, ``phase0_err``)."""

    @abstractmethod
    def n2_records(self, sweep, band, limits, af) -> tuple[dict, list]:
        """The family's N2 tables (named) and criteria rows between B1 and R6."""
