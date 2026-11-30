"""Run of v307: every law vs r302 (L1), SlipPY vs AxisForge (S1), the published rows (R1-R7).

``python -m studies.references.v_numerical.v300_lubrication.v307_lubricant_laws.study`` writes
``results/v307_check.csv`` (git-ignored) and prints the table. No figure: the checks are point values.
"""
from __future__ import annotations

from pathlib import Path

from axisforge.outputs._format import format_table, write_records_csv

from .check import check
from .construction import build

RESULTS = Path(__file__).resolve().parent / "results"
COLUMNS = (("id", "id", "s"), ("library", "library", "s"), ("name", "law", "s"), ("quantity", "quantity", "s"),
           ("measured", "measured", ".6g"), ("reference", "reference", ".6g"), ("err", "err", ".2e"),
           ("tol", "tol", ".1e"), ("verdict", "verdict", "s"))


def run(results=RESULTS) -> dict:
    """Every check; write and return the records."""
    rows = check(build())
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    write_records_csv(results / "v307_check.csv", rows)
    return {"check": rows}


def summary(rows: list[dict]) -> str:
    judged = [r for r in rows if r["verdict"] != "RECORD"]
    return (f"v307: {sum(r['verdict'] == 'PASS' for r in judged)} PASS, {sum(r['verdict'] == 'MISS' for r in judged)} "
            f"MISS of {len(judged)} judged; {len(rows) - len(judged)} RECORD")


if __name__ == "__main__":
    out = run()
    print(format_table(COLUMNS, out["check"]))
    print(summary(out["check"]))
