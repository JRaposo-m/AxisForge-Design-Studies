"""Entry of s001: ``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F] [--level L]``.

Runs the selected families and levels (all by default), writes each level folder and the summary (``outputs``,
default folder ``results/`` of the case); ``--export`` copies the level folders run to the vault (manual,
report-grade runs only).
"""
from __future__ import annotations

import argparse
import dataclasses

from axisforge.outputs._format import format_table

from . import STUDIES
from .outputs import RESULTS, export, write_summary


def main(argv=None) -> None:
    by_name = {s.name: s for s in STUDIES}
    parser = argparse.ArgumentParser(description="s001 by family and level")
    parser.add_argument("--family", choices=sorted(by_name))
    parser.add_argument("--level")
    parser.add_argument("--export", action="store_true",
                        help="copy the level folders to <TESE_VAULT>/07_Data/studies/s001 (environment variable)")
    args = parser.parse_args(argv)
    crit = []
    for cls in [by_name[args.family]] if args.family else STUDIES:
        inputs = cls.INPUTS()
        if args.level:
            if args.level not in inputs.levels:
                continue
            inputs = dataclasses.replace(inputs, levels=(args.level,))
        for lv, run in cls(inputs).run(RESULTS).items():
            r = run.provenance
            print(f"{cls.name} {lv}: {r['n_cases']} cases, {r['n_solved']} solved, {r['n_correct']} with no rule, "
                  f"rules {r['n_rule']}, {r['seconds_cases']:.1f} s cases, {r['seconds_total']:.1f} s total")
            crit += run.criteria
            if args.export:
                print("exported to", export(cls.name, lv))
    print(format_table([(k, k, "s") for k in ("family", "level", "id", "verdict", "detail")], crit))
    print(write_summary())


if __name__ == "__main__":
    main()
