"""Paper experiment runner: real-data baselines, threat matrix, and pre-registered tests of H1-H6.

Every hypothesis is operationalised BEFORE running, as an effect statistic with a 95% CI and a
fixed decision rule (`arena.scoring.sensitivity.verdict`): ACCEPT if the whole CI lies on the
hypothesised side of the threshold, REJECT if wholly on the other side, else INCONCLUSIVE.

CIs use a hierarchical bootstrap: outer unit = runs (dataset x model x seed), inner unit = the
attacked (initially-correct) test samples of each run. Seeds vary model init, data order and
attack randomness; train/test splits are fixed (`split_seed=0`).

Operationalisations
  H1  Black-box evasion severity per modality at each modality's standard imperceptibility
      budget (image L-inf 8/255 Square; tabular 0.1 sigma Square; text <=10% words TextFooler).
      Effect = S_text - max(S_image, S_tabular) > 0.
  H2  Clean-accuracy drop from in-loop FGSM-RS adversarial training, paired per test sample.
      Effect = drop_image - drop_tabular_MLP > 0.
  H3  Images, input-preprocessing defence (bit-depth + blur). benefit_x = RA(defended, x) - RA(base, PGD)
      for x = oblivious PGD (crafted on the base model) and x = BPDA (adaptive).
      Effect = benefit_BPDA / benefit_oblivious < 0.5 ("loses most of its benefit").
  H4  Protection P(defence, threat) = (I_undefended - I_defended) / I_undefended on the impact
      scale (undefined if I_undefended < 0.1; PGD at 8/255 images, 0.3 sigma tabular), with the defence
      pipeline re-run on the poisoned data. Effect = max(P(AT, backdoor), P(spectral, PGD)) < 0.2;
      the diagonal P(AT, PGD), P(spectral, backdoor) is reported as a sanity control.
  H5  Tabular, same black-box Square attack for both models. (a) S_MLP - S_XGB > 0 at 0.05 sigma;
      (b) XGB impact under the constraint-aware attack at 0.3 sigma >= 0.5. ACCEPT needs both.
  H6  `benchmark_bandit`: per-run query reduction 1 - q_UCB / q_RR (reach-and-hold 95% of the
      exhaustive worst case). Effect = 1 - mean(q_UCB) / mean(q_RR) >= 0.40 (ratio of means:
      per-run ratios explode when round-robin happens to start on the worst arm).

KNOWN LIMITATIONS (printed with the results): text attacks are lexicon-based TextFooler/
DeepWordBug variants with TF-IDF similarity (not counter-fitted embeddings + USE), so text
severities are lower bounds; CPU schedules under-train image models relative to published
figures (the gap is reported per row).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, get_attack
from arena.core.config import (
    DataConfig,
    ModelConfig,
    collect_library_versions,
    compute_config_hash,
    set_global_seed,
)
from arena.core.results_store import ResultsStore, new_run_id
from arena.data import load_dataset, select_attack_subset
from arena.defences import compose_defences
from arena.models import train_model
from arena.scanner import evaluate_attack_portfolio, persist_findings
from arena.scoring.sensitivity import hierarchical_bootstrap, verdict
from arena.search import benchmark_bandit

IMG_EPS = 8 / 255
# Published clean-accuracy references for the same model family (gap reported, not hidden).
PUBLISHED = {
    ("adult", "logreg"): 0.85, ("adult", "xgboost"): 0.87, ("adult", "mlp"): 0.85,
    ("fashion_mnist", "resnet18"): 0.93,  # bank/fraud are macro-F1: no comparable published figure
    ("cifar10", "resnet18"): 0.93, ("cifar10", "small_vit"): 0.80,
    ("imdb", "tfidf_logreg"): 0.89, ("imdb", "distilbert"): 0.89, ("ag_news", "tfidf_logreg"): 0.92,
    ("ag_news", "distilbert"): 0.94, ("sst2", "tfidf_logreg"): 0.80,
}


def matrix(mode: str) -> list[dict[str, Any]]:
    """Experiment matrix. fast = CPU-hours scale; full = paper protocol (1000 attacked samples)."""
    f = mode == "fast"
    tab = {"n_tr": 4000 if f else None, "n_te": 1000 if f else 4000, "epochs": 20, "lr": 1e-3, "bs": 128}
    img = {"n_te": 1000 if f else 10000, "lr": 1e-3, "bs": 128}
    txt = {"n_tr": 5000 if f else 25000, "n_te": 500 if f else 5000}
    hf = {"n_tr": 10, "n_te": 200 if f else 1000}
    return [
        {"modality": "tabular", "dataset": "adult", "model": "logreg", **tab},
        {"modality": "tabular", "dataset": "adult", "model": "xgboost", **tab},
        {"modality": "tabular", "dataset": "adult", "model": "mlp", **tab},
        {"modality": "tabular", "dataset": "credit_fraud", "model": "xgboost", **tab},
        {"modality": "tabular", "dataset": "bank_marketing", "model": "rf", **tab},
        {"modality": "tabular", "dataset": "bank_marketing", "model": "mlp", **tab},
        {"modality": "image", "dataset": "fashion_mnist", "model": "resnet18", **img,
         "n_tr": 10000 if f else None, "epochs": 4 if f else 15},
        {"modality": "image", "dataset": "cifar10", "model": "resnet18", **img,
         "n_tr": 10000 if f else None, "epochs": 8 if f else 30},
        {"modality": "image", "dataset": "cifar10", "model": "small_vit", **img,
         "n_tr": 10000 if f else None, "epochs": 8 if f else 30},
        {"modality": "text", "dataset": "imdb", "model": "tfidf_logreg", **txt},
        {"modality": "text", "dataset": "ag_news", "model": "tfidf_logreg", **txt},
        {"modality": "text", "dataset": "imdb", "model": "distilbert", **hf},
        {"modality": "text", "dataset": "ag_news", "model": "distilbert", **hf},
    ]


def _sev_values(success: np.ndarray | list | None, attack: str) -> np.ndarray | None:
    """Per-sample severity contributions: mean equals S = 10 (0.7 I + 0.3 E) for that run."""
    if success is None or len(success) == 0:
        return None
    a = get_attack(attack)
    e = (a.k_score + a.c_score + a.v_score) / 3.0
    return 10.0 * (0.7 * np.asarray(success, float) + 0.3 * e)


def _robust(target, X, y) -> np.ndarray:
    return (target.predict(X) == y).astype(float)


class _Collector:
    """Holds per-run arrays for each hypothesis; one list entry per run (outer bootstrap unit)."""

    def __init__(self) -> None:
        self.g: dict[str, list[np.ndarray]] = {}

    def add(self, key: str, arr: Any) -> None:
        if arr is not None and len(np.atleast_1d(arr)):
            self.g.setdefault(key, []).append(np.asarray(arr, float))

    def get(self, *keys: str) -> dict[str, list[np.ndarray]] | None:
        return {k: self.g[k] for k in keys} if all(k in self.g for k in keys) else None


def _run_one(spec: dict, seed: int, mode: str, n_attack: int, col: _Collector, device: str) -> dict:
    mod, ds_name, m_name = spec["modality"], spec["dataset"], spec["model"]
    ds = load_dataset(DataConfig(name=ds_name, modality=mod, source="real", max_train_samples=spec["n_tr"],
                                 max_test_samples=spec["n_te"]), seed=seed)
    mcfg = ModelConfig(name=m_name, epochs=spec.get("epochs", 3), learning_rate=spec.get("lr", 1e-3),
                       batch_size=spec.get("bs", 64), hidden_dims=[128, 64], n_estimators=200, max_depth=6)
    set_global_seed(seed)
    t0 = time.perf_counter()
    target = train_model(ds, mcfg, seed=seed, device=device)
    correct = _robust(target, ds.X_test, ds.y_test)
    from arena.core.runner import evaluate_target

    clean = evaluate_target(target, ds.X_test, ds.y_test, ds.primary_metric)
    row = {"modality": mod, "dataset": ds_name, "model": m_name, "seed": seed,
           "source": ds.metadata.get("source"), "primary_metric": ds.primary_metric,
           "clean_primary": clean["primary"], "clean_accuracy": clean["accuracy"],
           "macro_f1": clean["macro_f1"], "latency_ms": clean["latency_ms_per_sample"],
           "n_train": len(ds.y_train), "n_test": len(ds.y_test), "train_seconds": time.perf_counter() - t0}
    col.add(f"clean|{mod}|{ds_name}|{m_name}", correct)

    # ---- threat portfolio (all four families; "not applicable" rows keep their reason) ----
    eps = {"image": [IMG_EPS, 2 * IMG_EPS], "tabular": [0.1, 0.3], "text": [0.1, 0.2]}[mod]
    frozen = bool(target.metadata.get("frozen"))
    attacks = (["textfooler", "deepwordbug", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]
               if mod == "text" else
               ["fgsm", "pgd", "square", "hopskipjump", "corruption_suite", "distribution_shift", "label_flip", "backdoor"])
    findings = []
    for name in attacks:
        fam = get_attack(name).family
        e = [0.05] if fam == "poisoning" else [0.0] if fam == "shift" else [0.1, 0.25] if fam == "corruption" else eps
        findings += evaluate_attack_portfolio(
            target, ds, attacks=[name], epsilons=e, max_queries=(30 if frozen else 100) * n_attack,
            seed=seed, device=device, model_config=mcfg, n_samples=(min(n_attack, 50) if frozen else n_attack))
    for f in findings:
        f.update(modality=mod, dataset=ds_name, model=m_name, seed=seed)

    # ---- H1: black-box evasion at the standard budget ----
    h1_attack, h1_eps = ("textfooler", 0.1) if mod == "text" else ("square", IMG_EPS if mod == "image" else 0.1)
    h1 = next((f for f in findings if f["attack_name"] == h1_attack and f["status"] == "ok"
               and abs((f["epsilon"] or 0) - h1_eps) < 1e-9), None)
    if h1:
        col.add(f"h1|{mod}", _sev_values(h1["per_sample_success"], h1_attack))

    X_pool, y_pool, _ = select_attack_subset(target, ds.X_test, ds.y_test, max_samples=n_attack, seed=seed)

    # ---- H2: adversarial-training clean cost (images, tabular MLP) ----
    if (mod == "image" and m_name == "resnet18") or (mod == "tabular" and m_name == "mlp"):
        at_eps = IMG_EPS if mod == "image" else 0.1
        from arena.defences import AdversarialTrainingDefence

        at = AdversarialTrainingDefence(epsilon=at_eps).apply(target, ds, seed=seed, device=device)
        col.add(f"h2|{'image' if mod == 'image' else 'tabular'}", correct - _robust(at, ds.X_test, ds.y_test))
        row["at_clean_accuracy"] = float(_robust(at, ds.X_test, ds.y_test).mean())

        # ---- H4: cross-family protection (AT vs backdoor, spectral filter vs PGD) ----
        # H4 needs a non-trivial undefended impact: tabular at 0.3 sigma (0.1 sigma flips ~2%).
        b_pgd = AttackBudget(epsilon=IMG_EPS if mod == "image" else 0.3, steps=10, max_queries=10**9, seed=seed, n_samples=n_attack)
        b_bd = AttackBudget(epsilon=0.05, seed=seed, extra={"device": device})  # victim config from metadata
        spec_t = compose_defences(["spectral_signatures"], target, ds, seed=seed, device=device)
        s = {}
        for lab, tgt in (("none", target), ("at", at), ("spectral", spec_t)):
            s[("pgd", lab)] = get_attack("pgd").run(tgt, ds, b_pgd, X_eval=X_pool, y_eval=y_pool).robust_metric
            s[("bd", lab)] = get_attack("backdoor").run(tgt, ds, b_bd).attack_success_rate
        # protection on impact scale: 1 - RA is the evasion impact, ASR is the backdoor impact
        imp = {k: (1 - v if k[0] == "pgd" else v) for k, v in s.items()}
        # Protection undefined (NaN) when the undefended impact is < 0.1: ratios of noise.
        prot = lambda thr, d: (imp[(thr, "none")] - imp[(thr, d)]) / imp[(thr, "none")] if imp[(thr, "none")] >= 0.1 else np.nan  # noqa: E731
        p4 = [prot("bd", "at"), prot("pgd", "spectral"), prot("pgd", "at"), prot("bd", "spectral")]
        row["h4"] = {"impacts": {f"{k[0]}|{k[1]}": round(v, 4) for k, v in imp.items()},
                     "P_at_backdoor": p4[0], "P_spectral_pgd": p4[1], "P_at_pgd": p4[2], "P_spectral_backdoor": p4[3]}
        col.add(f"h4|{mod}", np.array([p4]))

    # ---- H3: preprocessing control, oblivious vs adaptive (images) ----
    if mod == "image" and m_name == "resnet18":
        b = AttackBudget(epsilon=IMG_EPS, steps=20, max_queries=10**9, seed=seed, n_samples=n_attack)
        base_res = get_attack("pgd").run(target, ds, b, X_eval=X_pool, y_eval=y_pool)
        prep = compose_defences(["input_preprocessing"], target, ds, seed=seed, device=device)
        oblivious = _robust(prep, base_res.X_adv.astype(np.float32), y_pool)
        adaptive = get_attack("bpda_adaptive").run(prep, ds, b, X_eval=X_pool, y_eval=y_pool)
        col.add("h3", np.c_[_robust(target, base_res.X_adv.astype(np.float32), y_pool), oblivious,
                            _robust(prep, adaptive.X_adv.astype(np.float32), y_pool)])

    # ---- H5: trees vs MLP on tabular (identical black-box attack) ----
    if mod == "tabular" and m_name in ("xgboost", "mlp"):
        for e, tag in ((0.05, "small"), (0.3, "large")):
            r = get_attack("square").run(target, ds, AttackBudget(epsilon=e, max_queries=100 * n_attack,
                                                                    seed=seed, n_samples=n_attack),
                                         X_eval=X_pool, y_eval=y_pool)
            col.add(f"h5|{m_name}|{tag}", r.per_sample_success)

    # ---- H6: bandit vs round-robin (one seed per target keeps CPU cost bounded) ----
    if mod in ("tabular", "image") and seed == 0:
        bm = benchmark_bandit(target, ds, seeds=list(range(5)), query_budget=40 * n_attack * 14,
                              n_pool=min(n_attack, 200), queries_per_sample=50)
        col.add("h6", np.array([[r["ucb_queries"], r["rr_queries"]] for r in bm["runs"]], float))
        row["bandit"] = bm
    return {"row": row, "findings": findings}


def _hypotheses(col: _Collector) -> list[dict[str, Any]]:
    out = []

    def add(hid, statement, groups, stat, thr, direction, note):
        if groups is None:
            out.append({"id": hid, "statement": statement, "verdict": "NOT RUN",
                        "evidence": "required runs unavailable (see skipped list)"})
            return
        ci = hierarchical_bootstrap(groups, stat, n_boot=2000)
        out.append({"id": hid, "statement": statement, "verdict": verdict(ci, thr, direction),
                    "effect": ci["estimate"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                    "threshold": f"{direction} {thr}", "bootstrap_unit": ci["unit"], "evidence": note})

    add("H1", "Text models have the highest evasion severity at equal visibility.",
        col.get("h1|text", "h1|image", "h1|tabular"),
        lambda m: m["h1|text"] - max(m["h1|image"], m["h1|tabular"]), 0.0, ">",
        "S_text - max(S_image, S_tabular), black-box evasion at standard budgets")
    add("H2", "Adversarial training costs more clean accuracy on images than on tabular MLPs.",
        col.get("h2|image", "h2|tabular"), lambda m: m["h2|image"] - m["h2|tabular"], 0.0, ">",
        "clean-accuracy drop (image) - drop (tabular MLP), paired per sample")

    def retained(m):
        ra_b, ra_o, ra_a = m["h3"]
        return (ra_a - ra_b) / (ra_o - ra_b) if (ra_o - ra_b) > 0.02 else np.nan

    add("H3", "Input preprocessing loses most of its benefit under adaptive attack.", col.get("h3"),
        retained, 0.5, "<", "fraction of oblivious-attack benefit retained under BPDA")
    h4 = {k: v for k, v in col.g.items() if k.startswith("h4|")}
    add("H4", "Evasion defences give little protection against poisoning and vice versa.",
        {"h4": [a for v in h4.values() for a in v]} if h4 else None,
        lambda m: np.nanmax([m["h4"][0], m["h4"][1]]), 0.2, "<",
        "max(P(AT->backdoor), P(spectral->PGD)); diagonal controls in the JSON")
    g5 = col.get("h5|mlp|small", "h5|xgboost|small", "h5|xgboost|large")
    add("H5a", "GBDTs resist small-budget attacks better than an MLP.", g5,
        lambda m: m["h5|mlp|small"] - m["h5|xgboost|small"], 0.0, ">", "impact(MLP) - impact(XGB) at 0.05 sigma")
    add("H5b", "...but fall to constraint-aware attacks.", g5,
        lambda m: m["h5|xgboost|large"], 0.5, ">", "XGB impact, constraint-aware Square at 0.3 sigma")
    add("H6", "UCB reaches 95% of worst-case severity with >=40% fewer queries than the fixed suite.",
        col.get("h6"), lambda m: 1 - m["h6"][0] / m["h6"][1], 0.4, ">",
        "query reduction 1 - mean(q_UCB)/mean(q_RR) (ratio of means; censored runs charged the budget)")
    if h4:
        diag = hierarchical_bootstrap({"h4": [a for v in h4.values() for a in v]}, lambda m: np.nanmin([m["h4"][2], m["h4"][3]]))
        out[3]["diagonal_control_min_protection"] = diag
    return out


def run_paper(mode: str = "fast", out_dir: str | Path = "outputs/paper", seeds: list[int] | None = None,
              only: list[str] | None = None, device: str = "cpu") -> dict[str, Any]:
    """Run the matrix, persist every finding (keyed by config hash), and test H1-H6."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = seeds or [0, 1, 2]
    n_attack = 100 if mode == "fast" else 1000
    store = ResultsStore(str(out / "paper_results.db"), str(out / "parquet"))
    libs = collect_library_versions()
    col, rows, findings, skipped = _Collector(), [], [], []
    for spec in matrix(mode):
        if only and spec["dataset"] not in only:
            continue
        for seed in seeds:
            tag = f"{spec['dataset']}/{spec['model']}/s{seed}"
            try:
                res = _run_one(spec, seed, mode, n_attack, col, device)
            except RuntimeError as exc:  # real dataset unavailable -> recorded, never substituted
                skipped.append({"run": tag, "reason": str(exc)[:300]})
                print(f"[skip] {tag}: {str(exc)[:120]}", flush=True)
                break
            r = res["row"]
            cfg_hash = compute_config_hash({"spec": spec, "mode": mode, "seed": seed})
            run_id = new_run_id(f"paper_{spec['dataset']}_{spec['model']}_s{seed}")
            store.log_run(run_id=run_id, config_hash=cfg_hash, experiment_name="paper", stage="experiment",
                          mode=mode, modality=r["modality"], dataset=r["dataset"], model_name=r["model"],
                          seed=seed, primary_metric=r["primary_metric"], clean_score=r["clean_primary"],
                          clean_accuracy=r["clean_accuracy"], macro_f1=r["macro_f1"], latency_ms=r["latency_ms"],
                          config_dict={"spec": spec, "mode": mode, "seed": seed, "source": r["source"]},
                          library_versions=libs, sync_parquet=False)
            persist_findings(store, run_id=run_id, config_hash=cfg_hash, modality=r["modality"],
                             dataset_name=r["dataset"], model_name=r["model"], seed=seed,
                             findings=res["findings"], lib_versions=libs)
            rows.append(r)
            findings += res["findings"]
            print(f"[done] {tag}: clean={r['clean_primary']:.3f} ({r['source']})", flush=True)
    store.sync_all_parquet()
    return export(out, mode, seeds, rows, findings, skipped, _hypotheses(col), libs)


def export(out: Path, mode, seeds, rows, findings, skipped, hyps, libs) -> dict[str, Any]:
    """Write summary CSV/LaTeX, findings CSV, hypotheses JSON and the analysis notebook."""
    runs = pd.DataFrame([{k: v for k, v in r.items() if k != "bandit"} for r in rows])
    summary = pd.DataFrame()
    if len(runs):
        summary = runs.groupby(["modality", "dataset", "model", "source", "primary_metric"]).agg(
            clean_mean=("clean_primary", "mean"), clean_std=("clean_primary", "std"),
            n_seeds=("seed", "nunique")).reset_index()
        summary["published"] = [PUBLISHED.get((d, m)) for d, m in zip(summary.dataset, summary.model)]
        summary["gap_to_published"] = summary["clean_mean"] - summary["published"]
        fdf = pd.DataFrame(findings)
        ok = fdf[fdf.status == "ok"]
        worst = ok.groupby(["dataset", "model", "seed"]).severity_score.max().groupby(["dataset", "model"]).agg(["mean", "std"])
        summary = summary.merge(worst.rename(columns={"mean": "worst_sev_mean", "std": "worst_sev_std"}),
                                left_on=["dataset", "model"], right_index=True, how="left")
        fdf.drop(columns=["details", "per_sample_success"], errors="ignore").to_csv(out / "findings.csv", index=False)
        runs.to_csv(out / "runs.csv", index=False)
    summary.to_csv(out / "results_summary.csv", index=False)
    (out / "results_summary.tex").write_text(summary.to_latex(index=False, float_format="%.3f", na_rep="--"),
                                             encoding="utf-8")
    bandit = [{"dataset": r["dataset"], "model": r["model"], **b} for r in rows
              for b in r.get("bandit", {}).get("runs", [])]
    pd.DataFrame(bandit).to_csv(out / "bandit_benchmark.csv", index=False)
    payload = {"mode": mode, "seeds": seeds, "bootstrap_unit": "runs (outer) > samples (inner)",
               "decision_rule": "ACCEPT/REJECT only if the 95% CI excludes the threshold",
               "hypotheses": hyps, "skipped": skipped, "library_versions": libs,
               "limitations": [x.strip() for x in __doc__.split("KNOWN LIMITATIONS")[1].split(";")]}
    (out / "hypotheses.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _notebook(out)
    _results_md(out, payload, summary)
    for h in hyps:
        ci = f"[{h.get('ci_low')}, {h.get('ci_high')}]" if "ci_low" in h else ""
        print(f"  [{h['verdict']:>12}] {h['id']}: effect={h.get('effect')} {ci} ({h['evidence']})")
    return payload


def _results_md(out: Path, payload: dict[str, Any], summary: pd.DataFrame) -> None:
    """Write RESULTS.md: generated from this run's data only, so it never drifts from the CSVs."""
    lines = [f"# ARENA results ({payload['mode']} mode, seeds {payload['seeds']})", "",
             "Generated by `arena reproduce --paper`; do not edit by hand.", "",
             f"Decision rule: {payload['decision_rule']}. Bootstrap: {payload['bootstrap_unit']}.", "",
             "## Hypotheses", "", "| H | Verdict | Effect | 95% CI | Threshold | Statistic |",
             "|---|---|---|---|---|---|"]
    for h in payload["hypotheses"]:
        ci = f"[{h['ci_low']}, {h['ci_high']}]" if "ci_low" in h else "--"
        lines.append(f"| {h['id']} | **{h['verdict']}** | {h.get('effect', '--')} | {ci} | "
                     f"{h.get('threshold', '--')} | {h['evidence']} |")
    lines += ["", "## Clean baselines and worst-case severity", ""]
    if len(summary):
        cols = ["modality", "dataset", "model", "primary_metric", "clean_mean", "clean_std",
                "published", "gap_to_published", "worst_sev_mean", "n_seeds"]
        t = summary[[c for c in cols if c in summary]].round(3).astype(str)
        lines += ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        lines += ["| " + " | ".join(r) + " |" for r in t.values.tolist()]
    if payload["skipped"]:
        lines += ["", "## Skipped (real data unavailable; never substituted)", ""]
        lines += [f"- `{s['run']}`: {s['reason']}" for s in payload["skipped"]]
    lines += ["", "## Known limitations", ""] + [f"- {x}" for x in payload["limitations"] if x]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _notebook(out: Path) -> None:
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    code = [
        "import json, pandas as pd\nimport plotly.express as px\n"
        "summary = pd.read_csv('results_summary.csv'); findings = pd.read_csv('findings.csv')\n"
        "hyp = json.load(open('hypotheses.json'))\nsummary",
        "pd.DataFrame(hyp['hypotheses'])[['id','verdict','effect','ci_low','ci_high','threshold','evidence']]",
        "pd.DataFrame(hyp['skipped'])",
        "ok = findings[findings.status == 'ok']\n"
        "px.box(ok, x='family', y='severity_score', color='modality', points='all',\n"
        "       title='ML-Severity by threat family and modality (all seeds)')",
        "heat = ok.groupby(['family','modality']).severity_score.max().unstack()\n"
        "px.imshow(heat, text_auto='.1f', title='Worst-case severity: threat family x modality')",
        "bandit = pd.read_csv('bandit_benchmark.csv')\n"
        "bandit.assign(reduction=1 - bandit.ucb_queries / bandit.rr_queries).groupby(['dataset','model']).reduction.describe()",
    ]
    nb["cells"] = [nbf.v4.new_markdown_cell(
        "# ARENA paper analysis\nGenerated by `arena reproduce --paper`. Verdicts use pre-registered "
        "decision rules with hierarchical-bootstrap 95% CIs (runs > samples).")] + [nbf.v4.new_code_cell(c) for c in code]
    nbf.write(nb, out / "arena_analysis.ipynb")
