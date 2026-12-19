"""End-to-end ARENA quick demo script (no external network required)."""

from __future__ import annotations

from pathlib import Path

from arena.core.config import load_config
from arena.scanner import make_ci_demo_artifacts, run_ci_scan, run_defend_and_arena


def main() -> None:
    print("1/3 Running Arena (defence search + 3-round self-play) on tabular Adult...")
    cfg = load_config("configs/tabular_adult.yaml", mode_override="fast")
    res = run_defend_and_arena(cfg, seed=42)
    print(f"    Recommended defence: {res['evolution']['recommended']['defence_combo']}")
    print(f"    Report HTML: {res['report']['html']}")

    print("2/3 Creating weak & hardened CI demo artifacts...")
    demo = make_ci_demo_artifacts(Path("outputs/ci_demo"))

    print("3/3 Running CI scans (weak vs hardened)...")
    weak_scan = run_ci_scan(model_path=demo["weak_model"], data_path=demo["data"], fail_on="high", out_dir="outputs/demo_scan_weak")
    hard_scan = run_ci_scan(model_path=demo["hardened_model"], data_path=demo["data"], fail_on="high", out_dir="outputs/demo_scan_hard")
    print(f"    Weak model passed CI? {weak_scan['passed']} (max severity {weak_scan['max_severity']:.2f})")
    print(f"    Hard model passed CI? {hard_scan['passed']} (max severity {hard_scan['max_severity']:.2f})")


if __name__ == "__main__":
    main()
