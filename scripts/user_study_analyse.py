"""Analyse the severity-validation user study (Phase I2): do people rank findings like ARENA does?

Input: the participants' rankings as CSV (columns participant_id, item_id, rank; rank 1 = most
severe) and KEY_hidden.json from user_study_build.py. Output (to --out): per-participant Kendall
tau with ARENA's ranking, the pooled mean tau with a bootstrap 95% CI over participants, and
inter-rater agreement (Kendall's W with the chi-square test), as JSON and CSV.

DECISIONS
* tau is tau-b between a participant's ranks and ARENA's severity order (higher severity = rank 1).
* Pooled tau = mean of per-participant taus; CI = percentile bootstrap over participants (2,000).
* Kendall's W (Kendall & Babington Smith, 1939) over complete rankings only; no tie correction is
  needed because ties are not allowed in the form.
* Refusal: real analysis REFUSES input that looks synthetic or placeholder (participant ids starting
  with demo/synthetic/placeholder/test, an is_demo/synthetic column set true, or fewer than 3
  participants). `--demo` instead GENERATES clearly fake responses so the pipeline can be shown; every
  demo output file and printed line is watermarked "DEMO - NOT REAL DATA". No participants or
  responses are ever invented outside --demo.

Usage:
  python scripts/user_study_analyse.py --responses responses.csv --key outputs/paper_v2/user_study/KEY_hidden.json
  python scripts/user_study_analyse.py --demo --key outputs/paper_v2/user_study/KEY_hidden.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, kendalltau

WATERMARK = "DEMO - NOT REAL DATA"
SUSPECT = ("demo", "synthetic", "placeholder", "test", "fake")


def arena_ranks(key: dict) -> pd.Series:
    sev = pd.Series({k: v["severity_score"] for k, v in key["items"].items()})
    return sev.rank(ascending=False, method="average")


def check_real(resp: pd.DataFrame) -> None:
    ids = resp.participant_id.astype(str).str.lower()
    if ids.str.startswith(SUSPECT).any():
        raise SystemExit("Refusing: participant ids look like demo/placeholder data. Use --demo for a demonstration.")
    for col in ("is_demo", "synthetic"):
        if col in resp and resp[col].astype(str).str.lower().isin(("1", "true", "yes")).any():
            raise SystemExit(f"Refusing: column '{col}' marks rows as synthetic. Use --demo for a demonstration.")
    if resp.participant_id.nunique() < 3:
        raise SystemExit("Refusing: fewer than 3 participants; agreement statistics are not meaningful.")


def kendalls_w(rank_matrix: np.ndarray) -> dict[str, float]:
    """rank_matrix: raters x items, complete rankings 1..n without ties."""
    m, n = rank_matrix.shape
    r = rank_matrix.sum(axis=0)
    s = float(((r - r.mean()) ** 2).sum())
    w = 12 * s / (m**2 * (n**3 - n))
    stat = m * (n - 1) * w
    return {"kendalls_w": round(w, 4), "chi2": round(stat, 3), "df": n - 1, "p_value": float(chi2.sf(stat, n - 1))}


def demo_responses(key: dict, n_participants: int = 8, seed: int = 0) -> pd.DataFrame:
    """Clearly fake responses for --demo only: ARENA's order plus Gaussian rank noise."""
    rng = np.random.default_rng(seed)
    base = arena_ranks(key)
    rows = []
    for p in range(n_participants):
        noisy = (base + rng.normal(0, 4, len(base))).rank(method="first")
        rows += [{"participant_id": f"demo_{p}", "item_id": k, "rank": int(v), "is_demo": True} for k, v in noisy.items()]
    return pd.DataFrame(rows)


def analyse(resp: pd.DataFrame, key: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    base = arena_ranks(key)
    wide = resp.pivot_table(index="participant_id", columns="item_id", values="rank")
    wide = wide[[c for c in base.index if c in wide.columns]]
    complete = wide.dropna()
    per = []
    for pid, row in wide.iterrows():
        r = row.dropna()
        t, p = kendalltau(base[r.index], r)
        per.append({"participant_id": pid, "n_items": len(r), "kendall_tau": float(t), "p_value": float(p)})
    per = pd.DataFrame(per)
    taus = per.kendall_tau.to_numpy()
    rng = np.random.default_rng(seed)
    boots = [np.mean(rng.choice(taus, len(taus))) for _ in range(n_boot)]
    return {"n_participants": int(len(per)), "n_items": int(len(base)),
            "pooled_tau": {"mean": round(float(np.mean(taus)), 4), "ci_low": round(float(np.quantile(boots, 0.025)), 4),
                           "ci_high": round(float(np.quantile(boots, 0.975)), 4), "unit": "participants"},
            "inter_rater": kendalls_w(complete.to_numpy()) if len(complete) >= 2 else None,
            "per_participant": per.to_dict("records")}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--responses", type=Path)
    p.add_argument("--key", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("outputs/paper_v2/user_study/analysis"))
    p.add_argument("--demo", action="store_true", help=f"generate fake responses; outputs watermarked '{WATERMARK}'")
    a = p.parse_args(argv)
    key = json.loads(a.key.read_text(encoding="utf-8"))
    if a.demo:
        resp = demo_responses(key)
    else:
        if a.responses is None:
            raise SystemExit("--responses is required (or pass --demo)")
        resp = pd.read_csv(a.responses)
        check_real(resp)
    res = analyse(resp, key)
    out = a.out / ("demo" if a.demo else "")
    out.mkdir(parents=True, exist_ok=True)
    if a.demo:
        res = {"WATERMARK": WATERMARK, **res}
    stem = "DEMO_NOT_REAL_" if a.demo else ""
    (out / f"{stem}user_study_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    per = pd.DataFrame(res["per_participant"])
    if a.demo:
        per.insert(0, "watermark", WATERMARK)
    per.to_csv(out / f"{stem}per_participant.csv", index=False)
    tag = f"[{WATERMARK}] " if a.demo else ""
    print(f"{tag}pooled tau = {res['pooled_tau']['mean']} [{res['pooled_tau']['ci_low']}, {res['pooled_tau']['ci_high']}]"
          f" over {res['n_participants']} participants; Kendall's W = {(res['inter_rater'] or {}).get('kendalls_w')}")


if __name__ == "__main__":
    sys.exit(main())
