"""Application report of one family and level: plain ASCII text, fixed width, one block per problematic bearing.

Written by ``results.run_level`` every time the level runs, to ``results/<family>/<level>/
s001_application_report.txt``; the same findings, one row per case and fired rule, are in ``findings.csv``.
"""
from __future__ import annotations

import textwrap
from collections import defaultdict
from pathlib import Path

from ._base import Family
from .evaluation import Rules

RULES, ST_BANDS = Rules.RULES, Rules.ST_BANDS

_W = 100
_RULE = {r.id: r for r in RULES}


def _wrap(label: str, text: str) -> list[str]:
    return textwrap.wrap(text, _W, initial_indent=f"    {label:<12}", subsequent_indent=" " * 16)


def _geometry(case: dict) -> tuple:
    return (case.get("envelope", ""), case.get("Dw_mm"), case.get("Dpw_mm"), case["Z"])


def write_report(fam: Family, lv: str, out: dict, path: Path) -> Path:
    """Write the report of one level from ``out`` (``results.run_level``: ``cases``, ``run``); return ``path``."""
    run, solved = out["run"], [c for c in out["cases"] if "error" not in c]
    lines = ["s001 radial load distribution: application report".upper(), "=" * _W,
             f"family   {fam.name} ({fam.kind}, n = {fam.n:g})      level {lv}: {run['question']}",
             f"commits  design-studies {run['repo_commit'][:10]}{' (dirty)' if run['repo_dirty'] else ''}"
             f"   AxisForge {run['axisforge_commit'][:10]}{' (dirty)' if run['axisforge_dirty'] else ''}",
             f"date     {run['date']}      solver tol {run['tol']}",
             f"ratings  C {run['C_source_text']}, C0 {run['C0_source_text']} (declared by the level, never "
             "switched)",
             f"cases    {run['n_cases']} distinct cases, {run['n_solved']} solved, {run['n_correct']} inside every "
             "limit (no rule fires)",
             "rules    " + "   ".join(f"{k}: {v}" for k, v in run["n_rule"].items())
             + "   (counts set by the chosen domain, not by the family)",
             "St / 5   " + "   ".join(f"{name}: {sum(c['St_band'] == name for c in solved)}" for _, name in ST_BANDS)
             + "   (factor on Q_max that Eq. 7.24 ignores)", "",
             "Application limits of the ratings and of the continuous load integral:"]
    for r in RULES:
        lines += [f"  {r.id}  {r.name}: finding when {r.limit_text}"] + _wrap("limits", r.limits) \
            + _wrap("source", r.source)
    lines += ["", "=" * _W]

    groups = defaultdict(list)
    for c in solved:
        groups[_geometry(c)].append(c)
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
        for rid, rule in _RULE.items():
            hit = [c for c in cs if rid in c["rules_failed"].split(";")]
            if not hit:
                continue
            vals = [c[f"{rid}_value"] for c in hit]
            lim = rule.limit(hit[0], fam.kind)
            lines.append(f"  {rid}  {rule.name}: value {min(vals):.4g}..{max(vals):.4g} vs limit {lim:.4g}"
                         f"  ({len(hit)} cases)")
            by_load = defaultdict(list)
            for c in hit:
                by_load[(round(c["k"], 6), c["Fr_N"])].append(c["s_um"])   # one bearing geometry: s per load
            for (k, Fr), ss in sorted(by_load.items()):
                lines += textwrap.wrap(f"k {k:<7g} F_r {Fr:>9.1f} N   s [um] = {', '.join(f'{s:g}' for s in sorted(set(ss)))}",
                                       _W, initial_indent=" " * 6, subsequent_indent=" " * 33)
            lines += _wrap("why", rule.why) + _wrap("recommended", rule.recommended)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return path
