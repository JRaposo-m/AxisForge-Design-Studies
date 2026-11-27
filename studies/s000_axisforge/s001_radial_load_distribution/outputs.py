"""What s001 writes: the level folders, the provenance, the application report, the summary and the export.

Per level, ``<results>/<family>/<level>/`` (cleared before writing): ``_run.json`` (commits, date, tol, run time,
counts, declared rating sources, the inputs object, named constants), ``s001_cases.csv``, ``s001_elements.csv``,
``s001_judge.csv``, ``s001_criteria.csv``, ``findings.csv``, ``s001_application_report.txt`` and ``figures/``.
Across levels: ``<results>/_summary.md`` and ``<results>/_criteria_all.csv``, rebuilt from the level folders whose
run finished (``_run.json`` present). :func:`export` copies a level folder to the vault named by the environment
variable ``TESE_VAULT`` (manual only). Functions, no state (D-0018 rule 3). Units: AxisForge mm, N, rad; degrees
only in the records (``*_deg``).
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
import textwrap
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import axisforge
import numpy as np
import scipy
from axisforge.outputs._format import read_records_csv, write_records_csv

from .evaluation import TOLERANCES, Rules, named_constants

if TYPE_CHECKING:
    from ._base import FamilyStudy, Level, LevelRun

RESULTS = Path(__file__).resolve().parent / "results"     # the s001 results (study.py); a class has no default
VAULT_ENV = "TESE_VAULT"                     # the vault root; export writes to <vault>/07_Data/studies/s001
VAULT_DATA_SUBDIR = Path("07_Data") / "studies" / "s001"
_REPO = Path(__file__).resolve().parents[3]
_AXISFORGE = Path(list(axisforge.__path__)[0]).resolve().parent   # namespace package: no __file__


def _git(path: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def provenance() -> dict:
    """Commit and dirty flag of this repository and of AxisForge."""
    return {"repo_commit": _git(_REPO, "rev-parse", "HEAD"), "repo_dirty": bool(_git(_REPO, "status", "--porcelain")),
            "axisforge_commit": _git(_AXISFORGE, "rev-parse", "HEAD"),
            "axisforge_dirty": bool(_git(_AXISFORGE, "status", "--porcelain"))}


def write_level(study: "FamilyStudy", level: "Level", run: "LevelRun", results_dir: Path, *, draw: bool = True,
                t0: float | None = None) -> Path:
    """Write the folder of one level (cleared first): the CSVs, the figures, ``_run.json`` and the report.
    ``t0``: the start of the level (``time.perf_counter``) for the recorded run time. Sets ``run.dir`` and
    ``run.provenance``; returns the folder."""
    t0 = time.perf_counter() - run.seconds_cases if t0 is None else t0
    out_dir = Path(results_dir) / study.name / level.name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    for name, recs in (("s001_cases", run.cases), ("s001_elements", run.elements), ("s001_judge", run.judge),
                       ("s001_criteria", run.criteria), ("findings", run.findings), *run.tables.items()):
        write_records_csv(out_dir / f"{name}.csv", recs,
                          fields=None if recs else ["case_id", "rule", "name", "value", "limit", "source"])
    run.dir = out_dir
    figs = level.figures(study, run, out_dir / "figures") if draw else []
    solved = [c for c in run.cases if "error" not in c]
    tol = study.tol(level.name)
    run.provenance = {"study": "s001", "family": study.name, "level": level.name,
                      "question": study.QUESTIONS[level.name],
                      **provenance(), "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                                   "scipy": scipy.__version__},
                      "date": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                      "tol": tol if tol is not None else "AxisForge default (1e-6)",
                      "criteria_tolerances": TOLERANCES,
                      "C_source": study.inputs.C_source, "C0_source": study.inputs.C0_source,
                      "C_source_text": solved[0]["C_source"] if solved else "",
                      "C0_source_text": solved[0]["C0_source"] if solved else "",
                      "n_cases": len(run.cases), "n_solved": len(solved),
                      "n_correct": sum(c["correct"] for c in solved),
                      "n_rule": {r.id: sum(r.id in c["rules_failed"].split(";") for c in solved) for r in Rules.RULES},
                      "rule_limits": {r.id: r.limit_text for r in Rules.RULES},
                      "criteria": {r["id"]: r["verdict"] for r in run.criteria},
                      "seconds_cases": round(run.seconds_cases, 2), "seconds_total": round(time.perf_counter() - t0, 2),
                      "figures": [p.name for p in figs], "inputs": dataclasses.asdict(study.inputs),
                      "constants": named_constants()}
    write_report(study, run, out_dir / "s001_application_report.txt")
    (out_dir / "_run.json").write_text(json.dumps(run.provenance, indent=1, default=str), encoding="utf-8")
    return out_dir


# ------------------------------------------------------------------------------------------- application report
_W = 100


def _wrap(label: str, text: str) -> list[str]:
    return textwrap.wrap(text, _W, initial_indent=f"    {label:<12}", subsequent_indent=" " * 16)


def write_report(study: "FamilyStudy", run: "LevelRun", path: Path) -> Path:
    """Application report of one family and level: plain ASCII text, fixed width, one block per problematic
    bearing (the same findings, one row per case and fired rule, are in ``findings.csv``); return ``path``."""
    prov, solved = run.provenance, [c for c in run.cases if "error" not in c]
    lines = ["s001 radial load distribution: application report".upper(), "=" * _W,
             f"family   {study.name} ({study.kind}, n = {study.n:g})      level {run.level}: {prov['question']}",
             f"commits  design-studies {prov['repo_commit'][:10]}{' (dirty)' if prov['repo_dirty'] else ''}"
             f"   AxisForge {prov['axisforge_commit'][:10]}{' (dirty)' if prov['axisforge_dirty'] else ''}",
             f"date     {prov['date']}      solver tol {prov['tol']}",
             f"ratings  C {prov['C_source_text']}, C0 {prov['C0_source_text']} (declared by the level, never "
             "switched)",
             f"cases    {prov['n_cases']} distinct cases, {prov['n_solved']} solved, {prov['n_correct']} inside every "
             "limit (no rule fires)",
             "rules    " + "   ".join(f"{k}: {v}" for k, v in prov["n_rule"].items())
             + "   (counts set by the chosen domain, not by the family)",
             "St / 5   " + "   ".join(f"{name}: {sum(c['St_band'] == name for c in solved)}"
                                      for _, name in Rules.ST_BANDS)
             + "   (factor on Q_max that Eq. 7.24 ignores)", "",
             "Application limits of the ratings and of the continuous load integral:"]
    for r in Rules.RULES:
        lines += [f"  {r.id}  {r.name}: finding when {r.limit_text}"] + _wrap("limits", r.limits) \
            + _wrap("source", r.source)
    lines += ["", "=" * _W]

    groups = defaultdict(list)
    for c in solved:
        groups[(c.get("envelope", ""), c.get("Dw_mm"), c.get("Dpw_mm"), c["Z"])].append(c)
    bad = {g: cs for g, cs in groups.items() if any(not c["correct"] for c in cs)}
    lines.append(f"{len(bad)} of {len(groups)} bearing geometries have findings.")
    for (env, Dw, Dpw, Z), cs in bad.items():
        c0 = cs[0]
        s_all = sorted({c["s_um"] for c in cs})
        lines += ["", "-" * _W,
                  f"BEARING  {env}  D_w {Dw:g} mm  D_pw {Dpw:g} mm  Z {Z}  gamma {c0.get('gamma', float('nan')):.4f}"
                  f"  s {s_all[0]:g}..{s_all[-1]:g} um ({len(s_all)} values)",
                  f"         C {c0['C_N']:.0f} N ({c0['C_source']})   C0 {c0['C0_N']:.0f} N ({c0['C0_source']})"
                  f"   {sum(not c['correct'] for c in cs)} of {len(cs)} cases with findings"]
        for rule in Rules.RULES:
            rid = rule.id
            hit = [c for c in cs if rid in c["rules_failed"].split(";")]
            if not hit:
                continue
            vals = [c[f"{rid}_value"] for c in hit]
            lim = rule.limit(hit[0], study.kind)
            lines.append(f"  {rid}  {rule.name}: value {min(vals):.4g}..{max(vals):.4g} vs limit {lim:.4g}"
                         f"  ({len(hit)} cases)")
            by_load = defaultdict(list)
            for c in hit:
                by_load[(round(c["k"], 6), c["Fr_N"])].append(c["s_um"])   # one bearing geometry: s per load
            for (k, Fr), ss in sorted(by_load.items()):
                lines += textwrap.wrap(f"k {k:<7g} F_r {Fr:>9.1f} N   s [um] = "
                                       f"{', '.join(f'{s:g}' for s in sorted(set(ss)))}",
                                       _W, initial_indent=" " * 6, subsequent_indent=" " * 33)
            lines += _wrap("why", rule.why) + _wrap("recommended", rule.recommended)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return path


# ------------------------------------------------------------------------------------------- across levels
def write_summary(results=RESULTS) -> Path:
    """``_summary.md`` (one row per level folder present) and ``_criteria_all.csv`` in ``results``."""
    results = Path(results)
    paths = sorted(results.glob("*/*/_run.json"))          # a level folder counts only when its run finished
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    crit = [r for p in paths for r in read_records_csv(p.parent / "s001_criteria.csv")]
    write_records_csv(results / "_criteria_all.csv", crit)
    ids = [r.id for r in Rules.RULES]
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
