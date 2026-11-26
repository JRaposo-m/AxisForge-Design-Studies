"""Entry of s001: ``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L]``.

Runs the selected families and levels (all by default), writes each level folder and the summary
(``results``); ``--export`` copies the level folders run to the vault (manual, report-grade runs only).
"""
from __future__ import annotations

import argparse

from axisforge.outputs._format import format_table

from . import FAMILIES
from .results import export, run_level, write_summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="s001 by family and level")
    parser.add_argument("--family", choices=sorted(FAMILIES))
    parser.add_argument("--level")
    parser.add_argument("--export", action="store_true", help="copy the level folders to the vault 07_Data")
    args = parser.parse_args(argv)
    crit = []
    for f in [args.family] if args.family else FAMILIES:
        for lv in [args.level] if args.level else FAMILIES[f].levels:
            if lv not in FAMILIES[f].levels:
                continue
            out = run_level(FAMILIES[f], lv)
            r = out["run"]
            print(f"{f} {lv}: {r['n_cases']} cases, {r['n_solved']} solved, {r['n_correct']} correct, "
                  f"rules {r['n_rule']}, {r['seconds_solve']:.1f} s solve, {r['seconds_total']:.1f} s total")
            crit += out["criteria"]
            if args.export:
                print("exported to", export(f, lv))
    print(format_table([(k, k, "s") for k in ("family", "level", "id", "verdict", "detail")], crit))
    print(write_summary())


if __name__ == "__main__":
    main()
