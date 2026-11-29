"""What s001 writes: the level folders, the provenance, the report, the summary, the export and the figures' frame.

Per level, ``<results>/<family>/<level>/`` (cleared before writing): ``s001_provenance.json`` (provenance only:
commits and dirty flags of design-studies, AxisForge and SlipPY, versions, date, run time, the inputs object, the
named constants, the dependencies, the levels that validate it, the figures), ``s001_cases.csv``,
``s001_elements.csv``, ``s001_judge.csv``, ``s001_findings.csv`` (levels with AxisForge cases), ``s001_criteria.csv``,
the level's tables, ``s001_report.txt``, ``figures.csv`` and ``figures/``. Across levels:
``<results>/_summary.md`` and ``<results>/_criteria_all.csv``, rebuilt from the level folders whose run finished
(provenance file present; counts recomputed from ``s001_cases.csv``). :func:`export` copies a level folder to the
vault named by the environment variable ``TESE_VAULT`` (manual only). Functions, no state (D-0018 rule 3).
Units: AxisForge mm, N, rad; degrees only in the records (``*_deg``).
"""
from __future__ import annotations

import csv
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING

import axisforge
import matplotlib
import numpy as np
import scipy
import slippy
from axisforge.outputs._format import read_records_csv, write_records_csv

from studies.outputs.l000_axisforge.plots import bearing_loads as plots
from studies.outputs.l000_axisforge.reports.application_report import application_report
from studies.references.r_analytical.r000_axisforge.r002_load_zone import sjovall_integrals

from .evaluation import TOLERANCES, Rules, jr_line, named_constants, phi_zone_at_st

if TYPE_CHECKING:
    from ._base import FamilyStudy, Level, LevelRun

RESULTS = Path(__file__).resolve().parent / "results"     # the s001 results (entry points); a class has no default
PROVENANCE = "s001_provenance.json"
VAULT_ENV = "TESE_VAULT"                     # the vault root; export writes to <vault>/07_Data/studies/s001
VAULT_DATA_SUBDIR = Path("07_Data") / "studies" / "s001"
_REPO = Path(__file__).resolve().parents[3]
_AXISFORGE = Path(list(axisforge.__path__)[0]).resolve().parent   # namespace package: no __file__
_SLIPPY = Path(slippy.__file__).resolve().parents[1]               # r02 runs SlipPY hertz_full (C6, F6, N3)


# ------------------------------------------------------------------------------------------- provenance
def _git(path: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def provenance() -> dict:
    """Commit and dirty flag of this repository, of AxisForge and of SlipPY."""
    out = {}
    for key, path in (("repo", _REPO), ("axisforge", _AXISFORGE), ("slippy", _SLIPPY)):
        out[f"{key}_commit"] = _git(path, "rev-parse", "HEAD")
        out[f"{key}_dirty"] = bool(_git(path, "status", "--porcelain"))
    return out


def inputs_hash(inputs) -> str:
    """SHA-256 (first 16 hex) of the inputs object without ``levels`` (which levels run is not an input of a
    level's numbers)."""
    data = {k: v for k, v in dataclasses.asdict(inputs).items() if k != "levels"}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]


def dependency(study: "FamilyStudy", run: "LevelRun") -> dict:
    """What a level read from another (``needs``): written to its folder in this run or in memory only, at which
    commits and with which inputs."""
    git = provenance()
    return {"written": run.dir is not None, "dir": str(run.dir) if run.dir else None,
            "repo_commit": git["repo_commit"], "repo_dirty": git["repo_dirty"], "inputs_hash": inputs_hash(study.inputs)}


def validated_by(study: "FamilyStudy", level: "Level", results_dir: Path) -> dict:
    """The verdict of each level of ``level.validated_by`` at the same commits (design-studies, AxisForge, SlipPY
    and their dirty flags), read from its folder (``s001_criteria.csv``), never run: ``{level: status}``."""
    out, git = {}, provenance()
    for lv in level.validated_by:
        folder = Path(results_dir) / study.name / lv
        try:
            prov = json.loads((folder / PROVENANCE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out[lv] = "not run at this commit"
            continue
        if any(prov.get(k) != v for k, v in git.items()):
            out[lv] = "not run at this commit"
            continue
        failed = [r["id"] for r in read_records_csv(folder / "s001_criteria.csv") if r["verdict"] == "FAIL"]
        out[lv] = "PASS" if not failed else "FAIL (" + ", ".join(failed) + ")"
    return out


def write_level(study: "FamilyStudy", level: "Level", run: "LevelRun", results_dir: Path, *, draw: bool = True,
                t0: float | None = None) -> Path:
    """Write the folder of one level (cleared first): the CSVs, the figures, the provenance and the report.
    ``t0``: the start of the level (``time.perf_counter``) for the recorded run time. Sets ``run.dir`` and
    ``run.provenance``; returns the folder."""
    t0 = time.perf_counter() - run.seconds_cases if t0 is None else t0
    out_dir = Path(results_dir) / study.name / level.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    cases = (("s001_cases", run.cases), ("s001_elements", run.elements), ("s001_judge", run.judge))
    for name, recs in (*(cases if level.AXISFORGE_CASES else ()), ("s001_criteria", run.criteria),
                       *((("s001_findings", run.findings),) if level.AXISFORGE_CASES else ()), *run.tables.items()):
        write_records_csv(out_dir / f"{name}.csv", recs,
                          fields=None if recs else ["case_id", "rule", "name", "value", "limit", "source"])
    run.dir = out_dir
    figs = level.figures(study, run, out_dir / "figures") if draw else []
    if run.figures:
        write_records_csv(out_dir / "figures.csv", run.figures)
    tol = study.tol(level.name)
    run.provenance = {"study": "s001", "family": study.name, "level": level.name,
                      "question": study.QUESTIONS[level.name], **provenance(),
                      "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                   "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
                      "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                      "seconds": {"cases": round(run.seconds_cases, 2), "total": None},
                      "tol": tol if tol is not None else "AxisForge default (1e-6)",
                      "criteria_tolerances": TOLERANCES,
                      "C_source": study.inputs.C_source, "C0_source": study.inputs.C0_source,
                      "inputs": dataclasses.asdict(study.inputs), "inputs_hash": inputs_hash(study.inputs),
                      "constants": named_constants(), "dependencies": run.dependencies,
                      "validated_by": validated_by(study, level, results_dir), "figures": [p.name for p in figs]}
    write_report(study, run, out_dir / "s001_report.txt")
    run.provenance["seconds"]["total"] = round(time.perf_counter() - t0, 2)
    (out_dir / PROVENANCE).write_text(json.dumps(run.provenance, indent=1, default=str), encoding="utf-8")
    return out_dir


def write_report(study: "FamilyStudy", run: "LevelRun", path: Path) -> Path:
    """The application report of one family and level (``studies/outputs`` report model): provenance and counts
    in the header, the levels that validate it, then one block per bearing geometry with findings."""
    prov, solved = run.provenance, [c for c in run.cases if "error" not in c]
    dirty = {k: " (dirty)" if prov[f"{k}_dirty"] else "" for k in ("repo", "axisforge", "slippy")}
    n_rule = {r.id: sum(r.id in c["rules_failed"].split(";") for c in solved) for r in Rules.RULES}
    header = [f"family   {study.name} ({study.kind}, n = {study.n:g})      level {run.level}: {prov['question']}",
              f"commits  design-studies {prov['repo_commit'][:10]}{dirty['repo']}"
              f"   AxisForge {prov['axisforge_commit'][:10]}{dirty['axisforge']}"
              f"   SlipPY {prov['slippy_commit'][:10]}{dirty['slippy']}",
              f"date     {prov['date']}      solver tol {prov['tol']}",
              f"ratings  C {solved[0]['C_source'] if solved else ''}, C0 {solved[0]['C0_source'] if solved else ''} "
              "(declared by the level, never switched)"]
    header += [f"validated by {lv}: {status} (at the same commits of design-studies, AxisForge, SlipPY)"
               for lv, status in prov["validated_by"].items()]
    header += [f"needs    {lv}: computed in this run, " + ("written to its folder" if d["written"] else
                                                          "in memory only (its folder not written)")
               for lv, d in prov["dependencies"].items()]
    header += [f"cases    {len(run.cases)} distinct cases, {len(solved)} solved, "
               f"{sum(c['correct'] for c in solved)} inside every limit (no rule fires)",
               "rules    " + "   ".join(f"{k}: {v}" for k, v in n_rule.items())
               + "   (counts set by the chosen domain, not by the family)",
               "St / 5   " + "   ".join(f"{name}: {sum(c['St_band'] == name for c in solved)}"
                                       for _, name in Rules.ST_BANDS)
               + "   (factor on Q_max that Eq. 7.24 ignores)"] + indicator_lines(study, solved)
    rules = [{k: getattr(r, k) for k in ("id", "name", "limit_text", "limits", "source", "why", "recommended")}
             for r in Rules.RULES]
    limits = {r.id: r for r in Rules.RULES}
    return application_report(path, "s001 radial load distribution: application report", header, rules, solved,
                              lambda rid, case: limits[rid].limit(case, study.kind))


def _range(values, fmt: str) -> str:
    vals = [v for v in values if v == v]
    return f"{min(vals):{fmt}}-{max(vals):{fmt}}" if vals else "-"


def indicator_lines(study: "FamilyStudy", cases: list[dict]) -> list[str]:
    """The report section "indicators" (recorded, not rules): ranges of ``phi_zone``, ``N_zone``, the counts of
    ``n_load``, ``Q1/Q_max``, ``Q2/Q_max`` (balls: the largest difference from the closed form), the band
    half-width; balls: the A1 boundary on the continuous curve as ``phi_zone`` (r03) and the discrete cases on the
    other side of it (phase 0, finite Z: the equivalence holds on the continuous curve only)."""
    if not cases:
        return []
    counts = {}
    for c in cases:
        counts[c["n_load"]] = counts.get(c["n_load"], 0) + 1
    lines = [f"indic.   phi_zone {_range([c['phi_zone'] for c in cases], '.4f')}   "
             f"N_zone {_range([c['N_zone'] for c in cases], '.3f')}   n_load (count) "
             + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
             f"         Q1/Q_max {_range([c['Q1_over_Qmax'] for c in cases], '.4f')}   "
             f"Q2/Q_max {_range([c['Q2_over_Qmax'] for c in cases], '.4f')}   band half-width "
             f"{_range([c.get('band_half_width', float('nan')) for c in cases], '.2%')}"
             "   (recorded, never a rule)"]
    if study.kind == "ball":
        cf = max(max(abs(c[f"Q{j}_over_Qmax"] - c[f"Q{j}_over_Qmax_cf"]) for j in (1, 2)) for c in cases)
        phi5 = phi_zone_at_st(5.0, study.n)
        above = sum(c["stribeck"] > 5.0 and c["phi_zone"] >= phi5 for c in cases)
        below = sum(c["stribeck"] <= 5.0 and c["phi_zone"] < phi5 for c in cases)
        lines += [f"         Q_j/Q_max closed form [1 - sin^2(pi j/Z)/sin^2(pi N_zone/2Z)]^n: max |solver - cf| {cf:.1e}",
                  f"         A1 on the continuous curve: St > 5 iff phi_zone < {phi5:.4f} (r03); discrete cases "
                  f"on the other side: {above} with St > 5, {below} with St <= 5"]
    return lines


# ------------------------------------------------------------------------------------------- across levels
def _counts(folder: Path) -> dict:
    """Cases, solved, no rule and per-rule counts of a level folder, from its ``s001_cases.csv`` (none: zeros)."""
    path = folder / "s001_cases.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8"))) if path.exists() else []
    solved = [r for r in rows if not r.get("error")]

    def rng(key, fmt):
        return _range([float(r[key]) for r in solved if r.get(key, "") != ""], fmt)
    return {"n_cases": len(rows), "n_solved": len(solved), "n_correct": sum(r["correct"] == "True" for r in solved),
            "n_rule": {r.id: sum(r.id in c["rules_failed"].split(";") for c in solved) for r in Rules.RULES},
            "indicators": [rng("phi_zone", ".4f"), rng("N_zone", ".3f"),
                           _range([int(r["n_load"]) for r in solved], "d"), rng("Q1_over_Qmax", ".4f"),
                           rng("band_half_width", ".2%")] if solved else ["-"] * 5}


def write_summary(results=RESULTS) -> Path:
    """``_summary.md`` (one row per level folder present) and ``_criteria_all.csv`` in ``results``."""
    results = Path(results)
    paths = sorted(results.glob(f"*/*/{PROVENANCE}"))     # a level folder counts only when its run finished
    runs = [{**json.loads(p.read_text(encoding="utf-8")), **_counts(p.parent)} for p in paths]
    crit = [r for p in paths for r in read_records_csv(p.parent / "s001_criteria.csv")]
    write_records_csv(results / "_criteria_all.csv", crit)
    ids = [r.id for r in Rules.RULES]
    head = ["family", "level", "cases", "solved", "no rule", *ids, "C / C0 source", "tol", "run [s]", "commit"]
    lines = ["---", "kind: results", "study: s001", f"date: {_dt.date.today().isoformat()}", "---",
             "# s001 results summary", "",
             "Cases are distinct physical cases. Rules A1, A2, A4 (application limits of the ratings, "
             "``evaluation.Rules``): number of cases where the rule fires. The counts follow from the chosen domain "
             "(load classes, clearances), not from the family: the boundaries are in figure F4b. The load-zone "
             "indicators (second table) are recorded, never a rule. Criteria per level: ``_criteria_all.csv``.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in runs:
        lines.append("| " + " | ".join(str(x) for x in (
            r["family"], r["level"], r["n_cases"], r["n_solved"], r["n_correct"], *(r["n_rule"][i] for i in ids),
            f"{r['C_source']} / {r['C0_source']}", r["tol"], r["seconds"]["total"],
            r["repo_commit"][:7] + ("+dirty" if r["repo_dirty"] else ""))) + " |")
    head = ["family", "level", "phi_zone", "N_zone", "n_load", "Q1/Q_max", "band half-width"]
    lines += ["", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join([r["family"], r["level"], *r["indicators"]]) + " |" for r in runs]
    path = results / "_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export(family: str, level: str, results=RESULTS, vault=None) -> Path:
    """Copy ``results/<family>/<level>/`` to ``<vault>/07_Data/studies/s001/<family>/<level>/<commit>/`` (manual,
    report-grade runs). ``vault``: the vault root, default the environment variable ``TESE_VAULT``.

    Refuses: no vault given; a run made from a dirty or unidentified tree of this repository, of AxisForge or of
    SlipPY (the commits would not be its provenance); a target folder that exists and is not empty (no merge into
    an old export).
    """
    vault = vault or os.environ.get(VAULT_ENV)
    if not vault:
        raise RuntimeError(f"export: no vault; set the environment variable {VAULT_ENV} to the vault root")
    src = Path(results) / family / level
    run = json.loads((src / PROVENANCE).read_text(encoding="utf-8"))
    keys = ("repo", "axisforge", "slippy")
    if any(run.get(f"{k}_dirty", True) or not run.get(f"{k}_commit") for k in keys):
        raise RuntimeError(f"{src}: run not made from a committed state of design-studies, AxisForge and SlipPY; "
                           "commit and run again before export")
    dst = Path(vault) / VAULT_DATA_SUBDIR / family / level / run["repo_commit"][:7]
    if dst.exists() and any(dst.iterdir()):
        raise RuntimeError(f"{dst}: export target exists and is not empty")
    shutil.copytree(src, dst, dirs_exist_ok=True)
    return dst


README = Path(__file__).resolve().parent / "README.md"
README_START = "<!-- results:start (generated by outputs.write_readme_results; do not edit) -->"
README_END = "<!-- results:end -->"


def readme_results(results=RESULTS) -> str:
    """The text of README section 9.2 from the level folders of ``results``: the commits of the run (refused unless
    every level comes from one clean commit of design-studies, AxisForge and SlipPY), per family and level the
    counts, the criteria as the code writes them, the indicator ranges and the figures."""
    results = Path(results)
    paths = sorted(results.glob(f"*/*/{PROVENANCE}"))
    if not paths:
        raise RuntimeError(f"{results}: no level folder with a provenance file; run the study first")
    provs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    keys = ("repo", "axisforge", "slippy")
    commits = {tuple(pv[f"{k}_commit"] for k in keys) for pv in provs}
    if len(commits) != 1 or any(pv[f"{k}_dirty"] or not pv[f"{k}_commit"] for pv in provs for k in keys):
        raise RuntimeError(f"{results}: the levels do not come from one clean commit; run the study again from a "
                           "clean committed tree before --readme")
    repo, af, sp = next(iter(commits))
    lines = [f"Run at design-studies `{repo[:7]}`, AxisForge `{af[:7]}`, SlipPY `{sp[:7]}` (all clean), "
             f"{min(pv['date'] for pv in provs)[:10]}; Python {provs[0]['versions']['python']}. Generated from "
             "`results/` by `--readme`.", ""]
    for p, pv in zip(paths, provs):
        c = _counts(p.parent)
        rules = ", ".join(f"{k} {v}" for k, v in c["n_rule"].items())
        lines += [f"**{pv['family']} {pv['level']}**: {c['n_cases']} cases, {c['n_solved']} solved, {c['n_correct']} "
                  f"with no rule ({rules}); run {pv['seconds']['total']:.0f} s. Indicators: phi_zone "
                  f"{c['indicators'][0]}, N_zone {c['indicators'][1]}, n_load {c['indicators'][2]}, Q1/Q_max "
                  f"{c['indicators'][3]}, band half-width {c['indicators'][4]}.", "",
                  "| id | verdict | detail |", "|---|---|---|"]
        lines += [f"| {r['id']} | {r['verdict']} | {str(r['detail']).replace('|', chr(92) + '|')} |"
                  for r in read_records_csv(p.parent / "s001_criteria.csv")]
        figs = p.parent / "figures.csv"
        if figs.exists():
            lines += ["", "Figures: " + ", ".join(f"`{r['file'].split('/')[-1]}`" for r in read_records_csv(figs))]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_readme_results(results=RESULTS, readme=README) -> Path:
    """Replace README section 9.2 between the markers by :func:`readme_results` (``--readme``); return the path."""
    readme = Path(readme)
    text = readme.read_text(encoding="utf-8")
    i, j = text.index(README_START) + len(README_START), text.index(README_END)
    readme.write_text(text[:i] + "\n" + readme_results(results) + text[j:], encoding="utf-8")
    return readme


# ------------------------------------------------------------------------------------------- figures
def plot(study: "FamilyStudy", run: "LevelRun", fig_id: str, model, records, fig_dir: Path, **kwargs) -> Path:
    """Draw one figure with the plot model ``model`` (``studies/outputs``), named
    ``<id>_s001_<family tag>_<level>_<what>.png`` (``study.FIGURES``), and index it in ``run.figures`` (id, file,
    plot model, variant, caption: the ``figures.csv`` of the level)."""
    name = f"{fig_id}_s001_{study.ABBR}_{run.level}_{study.FIGURES[run.level][fig_id]}"
    path = model(records, fig_dir, f"{fig_id}_s001", name=name, **kwargs)
    run.figures.append({"id": fig_id, "file": f"figures/{path.name}",
                        "plot_model": f"{model.__module__.removeprefix('studies.outputs.')}.{model.__name__}",
                        "variant": kwargs.get("variant", ""), "caption": kwargs.get("caption", "")})
    return path


def jr_points_by_load(run: "LevelRun") -> list[dict]:
    """``J_r(eps)`` of every judged AxisForge case, one series per ``F_r`` (records of ``load_zone_sweep``)."""
    return [{"epsilon": k["epsilon"], "quantity": "J_r", "y": k["J_r_AF"], "series": f"F_r = {k['Fr_N'] / 1e3:g} kN",
             "source": "AxisForge"} for k in run.judge if k["judged"]]


def jr_curve(study: "FamilyStudy", run: "LevelRun", fig_id: str, fig_dir: Path, points: list[dict], lines,
             caption: str, **kwargs) -> Path:
    """Shared builder (F3 of both families, F5): AxisForge ``J_r(eps)`` points on the continuous curves of
    Eq. 7.20 (``lines``: ``(n, label)`` pairs, r03), the limit ``J_r(0.5)`` at the family's ``n``."""
    recs = list(points)
    for n, label in lines:
        recs += jr_line(n, label)
    return plot(study, run, fig_id, plots.load_zone_sweep, recs, fig_dir, x="epsilon", x_label=r"$\varepsilon$",
                panels={"J_r": r"$J_r = F_r / (Z\,Q_{max})$"},
                limits={"J_r": round(sjovall_integrals(0.5, n=study.n)["J_r"], 4)},
                variant=f"jr_curve_{study.name}_{run.level}", caption=caption, **kwargs)
