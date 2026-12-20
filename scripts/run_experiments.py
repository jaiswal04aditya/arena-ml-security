"""Thin wrapper: `python scripts/run_experiments.py --mode fast` == `arena reproduce --paper --fast`."""

from __future__ import annotations

import argparse

from arena.experiments import run_paper


def main() -> None:
    p = argparse.ArgumentParser(description="Run the ARENA paper matrix and test H1-H6 (real data only).")
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument("--out-dir", default="outputs/paper_v2")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--only", nargs="*", help="filters: modality=image, dataset=adult, model=mlp, or dataset names")
    p.add_argument("--resume", action="store_true", help="skip finished units")
    a = p.parse_args()
    run_paper(mode=a.mode, out_dir=a.out_dir, seeds=a.seeds, only=a.only, resume=a.resume)


if __name__ == "__main__":
    main()
