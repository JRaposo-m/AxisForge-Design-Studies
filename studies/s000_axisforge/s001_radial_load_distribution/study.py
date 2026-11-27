"""Entry of s001: ``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F]
[--levels N1 N2] [--results DIR] [--export] [--readme]``.

Runs the selected families and levels (all by default) with ``FamilyStudy.run_from_args``, writes each level folder
and the summary (default folder ``results/`` of the case); ``--export`` copies the level folders run to the vault
(manual, report-grade runs only); ``--readme`` then regenerates README section 9.2 from the results folder
(``outputs.write_readme_results``: one clean commit only). One family alone: ``python -m ...s001_radial_load_distribution.deep_groove.study``
(or ``.cylindrical_roller.study``).
"""
from __future__ import annotations

import argparse

from . import STUDIES
from ._base import FamilyStudy
from .outputs import write_readme_results


def main(argv=None) -> None:
    by_name = {s.name: s for s in STUDIES}
    parser = argparse.ArgumentParser(description="s001 by family and level")
    parser.add_argument("--family", choices=sorted(by_name))
    FamilyStudy.add_arguments(parser)
    parser.add_argument("--readme", action="store_true", help="regenerate README section 9.2 from the results folder")
    args = parser.parse_args(argv)
    for cls in [by_name[args.family]] if args.family else STUDIES:
        cls.run_from_args(args)
    if args.readme:
        print("README section 9.2 written:", write_readme_results(args.results))


if __name__ == "__main__":
    main()
