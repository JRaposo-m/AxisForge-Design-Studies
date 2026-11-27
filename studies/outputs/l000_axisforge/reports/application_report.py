"""Application report of a set of solved bearing cases against rules: plain ASCII text, fixed width.

The case gives the header lines, the rules (as dicts) and the solved case records; the report lists the rules and
then one block per bearing geometry with findings: per fired rule the value range against its limit, the loads
and clearances where it fires, why, and what to run instead. No case formats a report by itself (D-0036
amendment item 3).
"""
from __future__ import annotations

import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Callable

__all__ = ["application_report"]

_W = 100


def _wrap(label: str, text: str) -> list[str]:
    return textwrap.wrap(text, _W, initial_indent=f"    {label:<12}", subsequent_indent=" " * 16)


def application_report(path, title: str, header: list[str], rules: list[dict], cases: list[dict],
                       limit: Callable[[str, dict], float]) -> Path:
    """Write the application report to ``path`` (ASCII, unencodable characters replaced) and return it.

    Parameters
    ----------
    title : str
        First line (printed in capitals, underlined).
    header : list of str
        The lines under the title (provenance, counts), printed as given.
    rules : list of dict
        ``id``, ``name``, ``limit_text``, ``limits``, ``source``, ``why``, ``recommended`` of every rule, in order.
    cases : list of dict
        The solved case records: ``envelope``, ``Dw_mm``, ``Dpw_mm``, ``Z``, ``gamma``, ``s_um``, ``C_N``,
        ``C_source``, ``C0_N``, ``C0_source``, ``k``, ``Fr_N``, ``correct``, ``rules_failed`` (``;``-joined ids) and
        ``<id>_value`` of each rule.
    limit : callable
        ``limit(rule_id, case) -> float``, the limit of a rule for a case.
    """
    lines = [title.upper(), "=" * _W, *header, "",
             "Application limits of the ratings and of the continuous load integral:"]
    for r in rules:
        lines += [f"  {r['id']}  {r['name']}: finding when {r['limit_text']}"] + _wrap("limits", r["limits"]) \
            + _wrap("source", r["source"])
    lines += ["", "=" * _W]
    groups = defaultdict(list)
    for c in cases:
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
        for rule in rules:
            rid = rule["id"]
            hit = [c for c in cs if rid in c["rules_failed"].split(";")]
            if not hit:
                continue
            vals = [c[f"{rid}_value"] for c in hit]
            lines.append(f"  {rid}  {rule['name']}: value {min(vals):.4g}..{max(vals):.4g} vs limit "
                         f"{limit(rid, hit[0]):.4g}  ({len(hit)} cases)")
            by_load = defaultdict(list)
            for c in hit:
                by_load[(round(c["k"], 6), c["Fr_N"])].append(c["s_um"])   # one bearing geometry: s per load
            for (k, Fr), ss in sorted(by_load.items()):
                lines += textwrap.wrap(f"k {k:<7g} F_r {Fr:>9.1f} N   s [um] = "
                                       f"{', '.join(f'{s:g}' for s in sorted(set(ss)))}",
                                       _W, initial_indent=" " * 6, subsequent_indent=" " * 33)
            lines += _wrap("why", rule["why"]) + _wrap("recommended", rule["recommended"])
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return path
