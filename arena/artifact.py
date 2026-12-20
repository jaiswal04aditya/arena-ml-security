"""Artifact metadata (Phase J6): hardware, runtimes and library versions -> <out>/artifact.json."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd

from arena.core.config import collect_library_versions


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": platform.platform(), "python": platform.python_version(),
                            "processor": platform.processor() or platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - torch is optional for metadata
        info["cuda"] = None
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    return info


def runtimes(run: Path) -> dict[str, Any]:
    p = run / "unit_timings.csv"
    if not p.exists():
        return {}
    t = pd.read_csv(p)
    t["kind"] = t.block.str.split(":").str[0]
    return {"total_hours": round(t.seconds.sum() / 3600, 3), "n_units": int(len(t)),
            "hours_by_block": (t.groupby("kind").seconds.sum() / 3600).round(3).to_dict(),
            "hours_by_dataset": (t.groupby("dataset").seconds.sum() / 3600).round(3).to_dict()}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def write_artifact_info(run: str | Path, out: str | Path = "outputs/paper_v2") -> Path:
    run, out = Path(run), Path(out)
    payload = {"git_commit": git_commit(), "run_dir": str(run), "hardware": hardware(), "runtimes": runtimes(run),
               "library_versions": collect_library_versions()}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "artifact.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
