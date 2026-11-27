"""Entry of s001: ``python -m studies.s000_axisforge.s001_radial_load_distribution.study [--family F]
[--levels N1 N2] [--results DIR] [--export]``.

Runs the selected families and levels (all by default) with ``FamilyStudy.run_from_args``, writes each level folder
and the summary (default folder ``results/`` of the case); ``--export`` copies the level folders run to the vault
(manual, report-grade runs only). One family alone: ``python -m ...s001_radial_load_distribution.deep_groove.study``
(or ``.cylindrical_roller.study``).
"""
from __future__ import annotations

import argparse

from . import STUDIES
from ._base import FamilyStudy


def main(argv=None) -> None:
    by_name = {s.name: s for s in STUDIES}
    parser = argparse.ArgumentParser(description="s001 by family and level")
    parser.add_argument("--family", choices=sorted(by_name))
    FamilyStudy.add_arguments(parser)
    args = parser.parse_args(argv)
    for cls in [by_name[args.family]] if args.family else STUDIES:
        cls.run_from_args(args)


if __name__ == "__main__":
    main()
