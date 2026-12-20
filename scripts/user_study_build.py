"""Build the severity-validation user-study kit (Phase I1) from a results store. No data is invented.

Samples N findings (default 20) spanning threat families, modalities and severity bands from
<run>/findings.csv (written by `arena reproduce`), strips every ARENA score, randomises the order,
and writes to --out:
  (a) form_items.csv  : one row per item, formatted for a Google Forms builder add-on
                        (columns: Question Title, Question Type, Help Text, Required);
  (b) study_sheet.html: a printable sheet with the same items and a ranking column;
  (c) KEY_hidden.json : the ARENA severity, band and components per item. Keep it away from
                        participants; user_study_analyse.py needs it.

DECISIONS
* Sampling: stratified round-robin over (family, band) cells, then modality, with a fixed seed, so
  the set spans families and bands rather than mirroring their frequencies. Only `ok` findings with
  severity > 0 from REAL data are eligible (a run on synthetic data is refused).
* Items describe what a security reviewer would see, in plain words: threat, access needed, budget,
  model/dataset, and the measured effect (clean vs attacked metric). Severity, band, K/C/V are hidden.
* Participants rank all items from 1 (most severe) to N. Ties are not allowed.

Usage: python scripts/user_study_build.py --run outputs/paper_v2/fast --out outputs/paper_v2/user_study [--n 20] [--seed 0]
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACCESS = {"white-box": "needs the model's internals (gradients)", "black-box": "needs only the model's outputs",
          "environmental": "no attacker: natural noise or data drift", "data": "needs to insert training data"}
FAMILY = {"evasion": "Adversarial input manipulation", "corruption": "Natural input corruption",
          "shift": "Distribution shift (newer or different data)", "poisoning": "Training-data poisoning"}


def describe(f: pd.Series) -> tuple[str, str]:
    """Plain-language title and description of one finding, without any ARENA score."""
    model = str(f.model).replace("zoo:", "")
    title = f"{FAMILY.get(f.family, f.family)} on a {f.modality} model ({f.dataset} / {model})"
    if f.family == "poisoning":
        budget = f"{float(f.epsilon) * 100:.2g}% of training rows poisoned"
        effect = f"attack success rate {float(f.attack_success_rate):.0%}"
    else:
        budget = "real shifted data" if f.family == "shift" else f"perturbation budget {float(f.epsilon):.3g}"
        effect = f"{f.primary_metric if 'primary_metric' in f else 'metric'} {float(f.clean_metric):.2f} -> {float(f.robust_metric):.2f} under attack"
    desc = f"Threat: {f.attack_name}. Access: {ACCESS.get(f.access, f.access)}. Budget: {budget}. Effect: {effect}."
    return title, desc


def sample(findings: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    ok = findings[(findings.status == "ok") & (findings.severity_score > 0)].copy()
    rng = np.random.default_rng(seed)
    ok = ok.iloc[rng.permutation(len(ok))]
    cells = [list(g.index) for _, g in ok.groupby(["family", "severity_band", "modality"])]
    order = rng.permutation(len(cells))
    cells = [cells[i] for i in order]
    picked: list = []
    while len(picked) < min(n, len(ok)):  # one item per cell per pass, so every cell is represented
        for c in cells:
            if c and len(picked) < n:
                picked.append(c.pop(0))
    out = ok.loc[picked]
    return out.iloc[rng.permutation(len(out))].reset_index(drop=True)


def build(run: Path, out: Path, n: int = 20, seed: int = 0) -> pd.DataFrame:
    findings = pd.read_csv(run / "findings.csv")
    runs = pd.read_csv(run / "runs.csv") if (run / "runs.csv").exists() else pd.DataFrame()
    if len(runs) and runs.source.astype(str).str.contains("synthetic").any():
        raise SystemExit("Refusing: this run contains synthetic data. The study must use real results.")
    if len(runs):
        findings = findings.merge(runs[["dataset", "model", "seed", "primary_metric"]].drop_duplicates(),
                                  on=["dataset", "model", "seed"], how="left")
    items = sample(findings, n, seed)
    out.mkdir(parents=True, exist_ok=True)
    rows, key = [], {}
    for k, f in items.iterrows():
        item = f"F{k + 1:02d}"
        title, desc = describe(f)
        rows.append({"Question Title": f"{item}: {title}", "Question Type": "LIST",
                     "Help Text": desc + f" Rank 1 = most severe, {len(items)} = least severe.", "Required": "TRUE"})
        key[item] = {"severity_score": float(f.severity_score), "severity_band": f.severity_band, "family": f.family,
                     "modality": f.modality, "impact": float(f.impact), "k": float(f.k_score), "c": float(f.c_score),
                     "v": float(f.v_score), "dataset": f.dataset, "model": f.model, "seed": int(f.seed),
                     "attack_name": f.attack_name, "epsilon": None if pd.isna(f.epsilon) else float(f.epsilon)}
    pd.DataFrame(rows).to_csv(out / "form_items.csv", index=False)
    body = "".join(f"<tr><td>{html.escape(r['Question Title'])}</td><td>{html.escape(r['Help Text'])}</td><td></td></tr>"
                   for r in rows)
    (out / "study_sheet.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>ML finding severity ranking</title>"
        "<style>body{font-family:serif;max-width:60em;margin:2em auto}td,th{border:1px solid #000;padding:4px;"
        "vertical-align:top}table{border-collapse:collapse}td:last-child{width:5em}</style></head><body>"
        f"<h1>Rank these {len(rows)} ML security findings by severity</h1><p>Write 1 next to the most severe "
        f"finding and {len(rows)} next to the least severe. Use every number once.</p><table><tr><th>Finding</th>"
        f"<th>Description</th><th>Rank</th></tr>{body}</table></body></html>", encoding="utf-8")
    (out / "KEY_hidden.json").write_text(json.dumps({"source_run": str(run), "seed": seed, "items": key}, indent=2),
                                         encoding="utf-8")
    print(f"wrote {len(rows)} items to {out} (families: {sorted(items.family.unique())}, "
          f"bands: {sorted(items.severity_band.unique())}, modalities: {sorted(items.modality.unique())})")
    return items


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True, type=Path, help="run directory containing findings.csv and runs.csv")
    p.add_argument("--out", default=Path("outputs/paper_v2/user_study"), type=Path)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    build(a.run, a.out, a.n, a.seed)


if __name__ == "__main__":
    sys.exit(main())
