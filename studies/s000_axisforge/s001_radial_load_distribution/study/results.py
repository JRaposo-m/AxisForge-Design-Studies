"""Run of s001 by family and level, and its results architecture (README section 9).

Each run solves ONE bearing alone (AxisForge ISO/TS 16281 ``solve_contact``: no shaft, no FEM node), under a
pure radial load on the local ``phi = 0``; the case is recorded with its ratings (``ratings``), judged by r03
(``master``) and checked against the application rules (``application``).

Per level, ``results/<family>/<level>/`` (cleared before writing): ``_run.json`` (commits, date, tol, run time,
counts, declared rating sources, input constants), ``s001_cases.csv``, ``s001_elements.csv``, ``s001_judge.csv``,
``s001_criteria.csv``, ``findings.csv``, ``s001_application_report.txt`` and ``figures/``. Across levels:
``results/_summary.md`` and ``results/_criteria_all.csv``, rebuilt from the level folders whose run finished
(``_run.json`` present). :func:`export` copies a level folder to the vault named by the environment variable
``TESE_VAULT`` (manual only).
Units: AxisForge mm, N, rad; degrees only in the records (``*_deg``).
"""
from __future__ import annotations

import datetime as _dt
import importlib
import json
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import axisforge
import numpy as np
import scipy
from axisforge.outputs._format import read_records_csv, write_records_csv
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.contact_solver import (
    ISO16281BallSolver, ISO16281RollerSolver)
from axisforge.solvers.machine_elements.bearings.load_distribution.iso_16281.validation import check_bearing_ready

from studies.r00_analytical_references.r03_load_zone import n_eff_roller

from . import application, common, ratings as _ratings, report
from ._base import Family
from .application import RULES, apply_rules
from .master import BALANCE_RTOL, TOLERANCES, criteria, judge, roller_groups
from .ratings import ratings

RESULTS = Path(__file__).resolve().parents[1] / "results"
VAULT_ENV = "TESE_VAULT"                     # the vault root; export writes to <vault>/07_Data/studies/s001
VAULT_DATA_SUBDIR = Path("07_Data") / "studies" / "s001"
_REPO = Path(__file__).resolve().parents[4]
_AXISFORGE = Path(list(axisforge.__path__)[0]).resolve().parent   # namespace package: no __file__
_SOLVER = {"ball": ISO16281BallSolver, "roller": ISO16281RollerSolver}


# ------------------------------------------------------------------------------------------- one run
def solve_bearing(kind: str, bearing, Fr_N: float, *, tol: float | None = None):
    """ISO/TS 16281 load distribution of ONE bearing alone, pure radial load, untilted rings.

    ``kind`` "ball": ``ISO16281BallSolver.solve_contact`` (Eqs (12)-(17)); "roller":
    ``ISO16281RollerSolver.solve_contact`` (Eqs (38)-(45), laminae). Initial guesses 0 -> AxisForge's own.
    The readiness check that ``solve()`` runs first is run here too. ``tol``: AxisForge's solver tolerance
    (``scipy.optimize.root``; ``None`` keeps its default 1e-6).
    """
    cls = _SOLVER[kind]
    check_bearing_ready(bearing, bearing.label, cls.CAPABILITY)
    solver = cls() if tol is None else cls(tol=tol)
    if kind == "ball":
        return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, Fa=0.0, delta_r_init=0.0, delta_a_init=0.0,
                                    psi=0.0, phi_Fr=0.0)
    return solver.solve_contact(bearing, Fr_xz=Fr_N, Fr_xy=0.0, delta_r_init=0.0, psi=0.0, phi_Fr=0.0)


def records(family: Family, bearing, result, Fr_N: float, tags: dict | None = None) -> tuple[dict, list[dict]]:
    """One case record and one record per rolling element; ``tags`` (the domain of the case) lead both.

    Case: the tags, then ``family``, ``s_um``, ``Fr_N``, ``Z``, ``delta_r_um``, ``delta_a_um`` (ball), ``Q_max_N``
    (the largest ACTUAL element load), ``n_loaded``, ``epsilon`` (Harris Eq. 7.12, ``1/2 (1 - s / (2 delta_r))``),
    ``psi_l_deg`` (Eq. 7.13), ``N_zone = Z psi_l / pi`` (mean number of elements in the load zone, independent of
    the phase of the set), ``J_r`` (``F_r / (Z Q_max)``, Eq. 7.19), ``stribeck`` (``Z Q_max / F_r``),
    ``residual_N``, ``balanced``, ``ok``, ``n_eval`` (AxisForge's ``n_iter``: residual evaluations, not
    iterations). Balls only (NaN for rollers): ``Q_line_N = cp (delta_r - s/2)^n``, Harris's ``Q_max`` of
    Eqs 7.15-7.22, the load of a (possibly virtual) element on the load line; it equals ``Q_max_N`` at phase 0
    (AxisForge always puts an element there, review F1.1) and differs as soon as the phase varies (N2a); the groups
    of derivation D2: ``delta_star_mm = (F_r / (Z cp))^(1/n)`` (the approach that would carry ``F_r`` with
    ``J_r = 1``, Eq. 7.22), ``s_hat = (s/2) / delta_star`` and ``cp_tilde = cp / (E* D_w^0.5)`` (``cp`` ISO
    Eq. (13) [N/mm^1.5], Johnson's ``E*`` of ``common`` [MPa], ``D_w`` [mm]: dimensionless); also the free contact
    angle ``alpha_0_deg`` and AxisForge's ``gamma_af = D_w cos(alpha_0) / D_pw`` (the gamma ``cp`` is computed
    with).
    Elements: the tags, then ``family``, ``s_um``, ``Fr_N``, ``j``, ``phi_deg`` (local, 0 on the load line), ``Q_N``,
    ``alpha_deg``.
    """
    tags = tags or {}
    row = result.row      # single-row result; roller Q_j = sum of the lamina loads q_jk (solve_contact)
    Q = np.asarray(row.Q_j, dtype=float)
    s, dr, Z = float(bearing.s), float(result.delta_r), int(bearing.Z)
    eps = 0.5 * (1.0 - s / (2.0 * dr)) if dr > 0.0 else math.nan
    psi_l = math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * eps))) if dr > 0.0 else math.nan
    case = {**tags, "family": family.name, "s_um": round(1e3 * s, 3), "Fr_N": Fr_N, "Z": Z,
            "delta_r_um": 1e3 * dr, "delta_a_um": 1e3 * float(result.delta_a),
            "Q_max_N": float(Q.max()), "Q_line_N": math.nan, "n_loaded": int((Q > 0.0).sum()), "epsilon": eps,
            "psi_l_deg": math.degrees(psi_l), "N_zone": Z * psi_l / math.pi,
            "J_r": Fr_N / (Z * float(Q.max())), "stribeck": Z * float(Q.max()) / Fr_N,
            "residual_N": float(result.residual), "balanced": bool(float(result.residual) <= BALANCE_RTOL * Fr_N),
            "ok": bool(result.ok), "n_eval": int(result.n_iter),
            "delta_star_mm": math.nan, "s_hat": math.nan, "cp_tilde": math.nan}
    if family.kind == "ball":
        cp = float(bearing.cp)
        delta_star = (Fr_N / (Z * cp)) ** (1.0 / family.n)
        case.update(alpha_0_deg=math.degrees(bearing.alpha_0), gamma_af=float(bearing.gamma),
                    Q_line_N=cp * max(dr - 0.5 * s, 0.0) ** family.n,
                    delta_star_mm=delta_star, s_hat=0.5 * s / delta_star,
                    cp_tilde=cp / (common.E_STAR * math.sqrt(float(bearing.Dw))),
                    C5_delta_a_err_mm=abs(float(result.delta_a) + bearing.A * math.sin(bearing.alpha_0)))
    else:
        # rollers, derivation D5: the groups s_hat_p, F_hat and the state of the most loaded roller (on the load
        # line at phase 0): u_max = (delta_r - s/2) / delta_p, its loaded length fraction lambda_c = sqrt(1 - e^-u)
        # and the continuous exponent n_eff(u) (r03; the review keeps these as descriptors, not as a rule A5)
        g = roller_groups(bearing, Fr_N)
        u = (dr - 0.5 * s) / g["delta_p_mm"]
        case.update(**g, Lwe_mm=float(bearing.Lwe), n_s=int(bearing.n_s), u_max=u,
                    lambda_c=math.sqrt(-math.expm1(-u)) if u > 0.0 else 0.0,
                    n_eff=n_eff_roller(u) if u > 0.0 else math.nan)
    elements =[{**tags, "family": family.name, "s_um": case["s_um"], "Fr_N": Fr_N, "j": j,
                 "phi_deg": math.degrees(p), "Q_N": float(q), "alpha_deg": math.degrees(float(a))}
                for j, (p, q, a) in enumerate(zip(row.phi_j, Q, row.alpha_j))]   # roller: alpha_j = alpha_0
    return case, elements


# ------------------------------------------------------------------------------------------- one level
def _git(path: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _provenance() -> dict:
    """Commit and dirty flag of this repository and of AxisForge."""
    return {"repo_commit": _git(_REPO, "rev-parse", "HEAD"), "repo_dirty": bool(_git(_REPO, "status", "--porcelain")),
            "axisforge_commit": _git(_AXISFORGE, "rev-parse", "HEAD"),
            "axisforge_dirty": bool(_git(_AXISFORGE, "status", "--porcelain"))}


def _constants(family: str) -> dict:
    """The upper-case constants of ``common``, of the family's ``inputs`` (geometry, N0 loads, N1 domain), of
    ``ratings`` (``B_M``, ``P_LIMIT_MPA``, ``RATING_STEEL``) and of ``application`` (rule limits, St bands):
    the inputs of the run."""
    mods = {"common": common, "inputs": importlib.import_module(f"{__package__}.{family}.inputs"),
            "ratings": _ratings, "application": application}
    return {key: {k: v for k, v in vars(m).items() if k.isupper() and isinstance(v, (int, float, str, tuple, list, dict))}
            for key, m in mods.items()}


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}


def run_level(fam: Family, lv: str, results=RESULTS, *, draw: bool = True) -> dict:
    """Solve, record, rate, judge and check every case of one level; write its folder (cleared first).

    A rating source that gives no value raises (``ratings.rating``); a solver error is recorded in the case
    (``error``) and the case is not judged. Returns ``{"cases", "elements", "judge", "criteria", "findings",
    "run", "dir"}``.
    """
    level = fam.levels[lv]
    t0 = time.perf_counter()
    cases, elements, judged, findings = [], [], [], []
    for i, c in enumerate(level.cases(level)):
        bearing, Fr, tags = c["bearing"], c["Fr_N"], c["tags"]
        cid = f"{fam.name}/{lv}/{i:04d}"
        rated = ratings(level, fam.kind, bearing, c, cid)
        try:
            result = solve_bearing(fam.kind, bearing, Fr, tol=level.tol)
        except Exception as exc:                                  # noqa: BLE001 -- recorded, not hidden
            cases.append({"case_id": cid, **tags, "family": fam.name, "s_um": round(1e3 * float(bearing.s), 3),
                          "Fr_N": Fr, **rated, "error": f"{type(exc).__name__}: {exc}"})
            judged.append({"case_id": cid, "family": fam.name, "level": lv, "s_um": cases[-1]["s_um"], "Fr_N": Fr,
                           "judged": False})
            continue
        case, rows = records(fam, bearing, result, Fr, tags)
        # k: the level's class when it set F_r = k C0 (same C0 as the record, ratings.ratings), else F_r / C0
        case = {"case_id": cid, **case, **rated, "k": tags.get("k", Fr / rated["C0_N"])}
        findings += apply_rules(case, fam.kind, cid)
        cases.append(case)
        elements += rows
        judged.append({"case_id": cid, **judge(fam, bearing, case, rows)})
    crit = criteria(fam, lv, cases, judged)
    out = {"cases": cases, "elements": elements, "judge": judged, "criteria": crit, "findings": findings}
    tables = {}
    if level.extra is not None:                      # the level's own analyses (N2: r03), before the folder is cleared
        tables, more = level.extra(fam, level, out, Path(results))
        crit += more
    seconds_cases = time.perf_counter() - t0          # generation, solves, ratings, judge, criteria, extra analyses

    out_dir = Path(results) / fam.name / lv
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for name, recs in (("s001_cases", cases), ("s001_elements", elements), ("s001_judge", judged),
                       ("s001_criteria", crit), ("findings", findings), *tables.items()):
        write_records_csv(out_dir / f"{name}.csv", recs,
                          fields=None if recs else ["case_id", "rule", "name", "value", "limit", "source"])
    out.update(tables=tables, dir=out_dir)
    figs = []
    if draw:
        figs = importlib.import_module(f"{__package__}.{fam.name}.figures").figures(fam, lv, out, out_dir / "figures")
    solved = [c for c in cases if "error" not in c]
    out["run"] = {"study": "s001", "family": fam.name, "level": lv, "question": level.question,
                  **_provenance(), "versions": _versions(),
                  "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                  "tol": level.tol if level.tol is not None else "AxisForge default (1e-6)",
                  "criteria_tolerances": TOLERANCES,
                  "C_source": level.C_source, "C0_source": level.C0_source,
                  "C_source_text": solved[0]["C_source"] if solved else "",
                  "C0_source_text": solved[0]["C0_source"] if solved else "",
                  "n_cases": len(cases), "n_solved": len(solved), "n_correct": sum(c["correct"] for c in solved),
                  "n_rule": {r.id: sum(r.id in c["rules_failed"].split(";") for c in solved) for r in RULES},
                  "rule_limits": {r.id: r.limit_text for r in RULES},
                  "criteria": {r["id"]: r["verdict"] for r in crit},
                  "seconds_cases": round(seconds_cases, 2), "seconds_total": round(time.perf_counter() - t0, 2),
                  "figures": [p.name for p in figs], "constants": _constants(fam.name)}
    report.write_report(fam, lv, out, out_dir / "s001_application_report.txt")
    (out_dir / "_run.json").write_text(json.dumps(out["run"], indent=1, default=str), encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------- across levels
def write_summary(results=RESULTS) -> Path:
    """``_summary.md`` (one row per level folder present) and ``_criteria_all.csv`` in ``results``."""
    results = Path(results)
    paths = sorted(results.glob("*/*/_run.json"))          # a level folder counts only when its run finished
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    crit = [r for p in paths for r in read_records_csv(p.parent / "s001_criteria.csv")]
    write_records_csv(results / "_criteria_all.csv", crit)
    ids = [r.id for r in RULES]
    head = ["family", "level", "cases", "solved", "no rule", *ids, "C / C0 source", "tol", "run [s]", "commit"]
    lines = ["---", "kind: results", "study: s001", f"date: {_dt.date.today().isoformat()}", "---",
             "# s001 results summary", "",
             "Cases are distinct physical cases. Rules A1-A4 (application limits of the ratings and of the "
             "continuous load integral, ``study/application.py``): number of cases where the rule fires. The counts "
             "follow from the chosen domain (load classes, clearances), not from the family: the boundaries are "
             "in figure F4b. Criteria per level: ``_criteria_all.csv``.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        lines.append("| " + " | ".join(str(x) for x in (
            r["family"], r["level"], r["n_cases"], r["n_solved"], r["n_correct"], *(r["n_rule"][i] for i in ids),
            f"{r['C_source']} / {r['C0_source']}", r["tol"], r["seconds_total"],
            r["repo_commit"][:7] + ("+dirty" if r["repo_dirty"] else ""))) + " |")
    path = results / "_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export(family: str, level: str, results=RESULTS, vault=None) -> Path:
    """Copy ``results/<family>/<level>/`` to ``<vault>/07_Data/studies/s001/<family>/<level>/<commit>/`` (manual,
    report-grade runs). ``vault``: the vault root, default the environment variable ``TESE_VAULT``.

    Refuses: no vault given; a run made from a dirty or unidentified tree of this repository or of AxisForge (the
    commits would not be its provenance); a target folder that exists and is not empty (no merge into an old
    export).
    """
    vault = vault or os.environ.get(VAULT_ENV)
    if not vault:
        raise RuntimeError(f"export: no vault; set the environment variable {VAULT_ENV} to the vault root")
    src = Path(results) / family / level
    run = json.loads((src / "_run.json").read_text(encoding="utf-8"))
    if run["repo_dirty"] or run["axisforge_dirty"] or not run["repo_commit"] or not run["axisforge_commit"]:
        raise RuntimeError(f"{src}: run not made from a committed state of design-studies and AxisForge; commit "
                           "and run again before export")
    dst = Path(vault) / VAULT_DATA_SUBDIR / family / level / run["repo_commit"][:7]
    if dst.exists() and any(dst.iterdir()):
        raise RuntimeError(f"{dst}: export target exists and is not empty")
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst
