"""Runs ONE third-party tool inside the isolated venv (.venv-baselines); called by baseline_tools.py.

Does not import arena. Reads <workdir>/model.joblib and <workdir>/data.csv (column `label` is the
target; tabular features or a `text` column) and writes <workdir>/result.json.
Usage: python scripts/_baseline_runner.py {giskard|counterfit} <workdir> {tabular|text}
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path


def giskard_scan(work: Path, modality: str) -> dict:
    import giskard
    import joblib
    import pandas as pd

    df = pd.read_csv(work / "data.csv")
    model = joblib.load(work / "model.joblib")
    feats = [c for c in df.columns if c != "label"]

    def predict(d):  # noqa: ANN001, ANN202
        x = d["text"].astype(str).tolist() if modality == "text" else d[feats].to_numpy(dtype=float)
        return model.predict_proba(x)

    gm = giskard.Model(model=predict, model_type="classification", classification_labels=[0, 1], feature_names=feats)
    gds = giskard.Dataset(df, target="label", column_types={"text": "text"} if modality == "text" else None)
    t0 = time.perf_counter()
    res = giskard.scan(gm, gds, raise_exceptions=False, verbose=False)
    issues = [{"group": getattr(getattr(i, "group", None), "name", str(getattr(i, "group", ""))),
               "level": str(getattr(i, "level", "")), "detector": type(i).__name__,
               "description": str(getattr(i, "description", ""))[:200]} for i in res.issues]
    levels = {}
    for i in issues:
        levels[i["level"]] = levels.get(i["level"], 0) + 1
    return {"status": "ok", "families": ["corruption"], "n_findings": len(issues), "n_constraint_valid": None,
            "worst_severity": None, "levels": levels, "issues": issues, "scan_seconds": round(time.perf_counter() - t0, 1),
            "groups": sorted({i["group"] for i in issues}), "version": giskard.__version__,
            "ci_usable": "partial: test-suite API and HTML report; no exit-code gate, no SARIF"}


def counterfit_probe(work: Path, modality: str) -> dict:
    import counterfit  # noqa: F401

    return {"status": "not run: Counterfit installs, but attacks need a hand-written CFTarget class and its "
                      "interactive CLI; no non-interactive scan entry point exists to compare on equal terms",
            "families": [], "version": getattr(counterfit, "__version__", "unknown")}


def main() -> None:
    tool, work, modality = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    try:
        out = giskard_scan(work, modality) if tool == "giskard" else counterfit_probe(work, modality)
    except Exception as exc:  # noqa: BLE001 - the failure IS the result
        out = {"status": f"not run: {type(exc).__name__}: {str(exc)[:300]}", "families": []}
    (work / "result.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
