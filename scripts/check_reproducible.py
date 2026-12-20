"""Check that the fast-mode paper tables are byte-identical across two fresh runs (Phase J6).

Runs the same subset of the paper matrix twice into two empty directories and compares every
deterministic output byte for byte: findings.csv, runs.csv, results_summary.csv/.tex,
bandit_benchmark.csv, defence_sanity.csv, hypotheses.json and tables/*. Wall-clock files
(unit_timings.csv, fidelity_timings.csv) and the SQLite/Parquet stores are excluded by design.

Exit code 0 = identical, 1 = differences (listed). In Docker this is the "fresh clone" check; on a
host it checks run-to-run determinism. Results are NOT expected to match across different BLAS
builds or CPUs in the last floating-point digits.

Usage: python scripts/check_reproducible.py [--out outputs/repro_check] [--only dataset=adult --only model=logreg] [--seed 0 ...]
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

from arena.experiments import run_paper

DETERMINISTIC = ["findings.csv", "runs.csv", "results_summary.csv", "results_summary.tex", "bandit_benchmark.csv",
                 "defence_sanity.csv", "hypotheses.json"]


def compare(a: Path, b: Path) -> list[str]:
    files = DETERMINISTIC + sorted(p.relative_to(a).as_posix() for p in (a / "tables").glob("*") if p.is_file())
    diffs = []
    for f in files:
        pa, pb = a / f, b / f
        if pa.exists() != pb.exists():
            diffs.append(f"{f}: present in only one run")
        elif pa.exists() and not filecmp.cmp(pa, pb, shallow=False):
            diffs.append(f"{f}: differs")
    return diffs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=Path("outputs/repro_check"))
    p.add_argument("--only", action="append", default=None)
    p.add_argument("--seed", type=int, action="append", default=None)
    a = p.parse_args(argv)
    only = a.only or ["dataset=adult", "model=logreg"]
    seeds = a.seed or [0, 1, 2]
    for run in ("run_a", "run_b"):
        shutil.rmtree(a.out / run, ignore_errors=True)
        run_paper(mode="fast", out_dir=a.out / run, seeds=seeds, only=only, adaptive_seeds=False)
    diffs = compare(a.out / "run_a", a.out / "run_b")
    report = "IDENTICAL" if not diffs else "DIFFERENT:\n  " + "\n  ".join(diffs)
    (a.out / "report.txt").write_text(f"only={only} seeds={seeds}\n{report}\n", encoding="utf-8")
    print(report)
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main())
