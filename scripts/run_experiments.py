"""Run cross-modality ARENA experiments, test H1-H6 honestly, export CSV/LaTeX & .ipynb."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import nbformat as nbf
import numpy as np
import pandas as pd

from arena.attacks import AttackBudget, get_attack
from arena.core.config import (
    DataConfig,
    ModelConfig,
    collect_library_versions,
    compute_config_hash,
    detect_device,
    set_global_seed,
)
from arena.core.results_store import ResultsStore, new_run_id
from arena.core.runner import evaluate_target
from arena.data import load_dataset
from arena.defences import compose_defences
from arena.models import train_model
from arena.report import generate_full_report
from arena.scanner import evaluate_attack_portfolio, persist_findings
from arena.scoring import bootstrap_ci, compute_severity
from arena.search import (
    UCBBanditSearch,
    default_arms_for_modality,
    queries_to_reach_fraction,
    run_round_robin_baseline,
    run_selfplay_arena,
)


def _matrix(mode: str) -> list[dict[str, Any]]:
    n_tr_tab, n_te_tab = (420, 160) if mode == "fast" else (1200, 400)
    n_tr_img, n_te_img = (240, 100) if mode == "fast" else (600, 200)
    n_tr_txt, n_te_txt = (240, 100) if mode == "fast" else (800, 240)
    epochs_tab = 4 if mode == "fast" else 8
    epochs_img = 6 if mode == "fast" else 10
    return [
        {"modality": "tabular", "dataset": "adult", "model": "logreg", "n_tr": n_tr_tab, "n_te": n_te_tab, "epochs": epochs_tab, "lr": 0.003},
        {"modality": "tabular", "dataset": "adult", "model": "xgboost", "n_tr": n_tr_tab, "n_te": n_te_tab, "epochs": epochs_tab, "lr": 0.003},
        {"modality": "tabular", "dataset": "adult", "model": "mlp", "n_tr": n_tr_tab, "n_te": n_te_tab, "epochs": epochs_tab, "lr": 0.005},
        {"modality": "tabular", "dataset": "credit_fraud", "model": "xgboost", "n_tr": n_tr_tab + 200, "n_te": n_te_tab + 80, "epochs": epochs_tab, "lr": 0.003},
        {"modality": "tabular", "dataset": "bank_marketing", "model": "rf", "n_tr": n_tr_tab, "n_te": n_te_tab, "epochs": epochs_tab, "lr": 0.003},
        {"modality": "image", "dataset": "fashion_mnist", "model": "resnet18", "n_tr": n_tr_img, "n_te": n_te_img, "epochs": epochs_img, "lr": 0.005},
        {"modality": "image", "dataset": "cifar10", "model": "small_vit", "n_tr": n_tr_img, "n_te": n_te_img, "epochs": epochs_img + 2, "lr": 0.005},
        {"modality": "text", "dataset": "imdb", "model": "tfidf_logreg", "n_tr": n_tr_txt, "n_te": n_te_txt, "epochs": epochs_tab, "lr": 0.003},
        {"modality": "text", "dataset": "ag_news", "model": "tfidf_logreg", "n_tr": n_tr_txt, "n_te": n_te_txt, "epochs": epochs_tab, "lr": 0.003},
    ]


def _build_notebook(out_path: Path, summary_csv: Path, hyp_json: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# ARENA Experiment Analysis & Hypothesis Tests (H1-H6)\n"
            "Generated automatically by `scripts/run_experiments.py` (3 seeds, 95% bootstrap CIs)."
        ),
        nbf.v4.new_code_cell(
            "import json\nimport pandas as pd\n"
            f"summary = pd.read_csv(r'{summary_csv.as_posix()}')\n"
            f"hyps = json.loads(open(r'{hyp_json.as_posix()}').read())\n"
            "summary.head(20)"
        ),
        nbf.v4.new_code_cell(
            "pd.DataFrame(hyps['hypotheses'])"
        ),
        nbf.v4.new_code_cell(
            "import plotly.express as px\n"
            "fig = px.bar(summary, x='dataset', y='mean_severity', color='modality', "
            "barmode='group', title='Mean Worst-Case ML-Severity by Dataset & Modality')\n"
            "fig"
        ),
    ]
    nb["cells"] = cells
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, out_path)


def run_all_experiments(mode: str = "fast", out_dir: Path = Path("outputs/paper")) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    store = ResultsStore("outputs/arena_results.db", "outputs/parquet")
    lib_versions = collect_library_versions()
    device = detect_device("auto")
    seeds = [42, 43, 44]
    specs = _matrix(mode)

    all_findings: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # Track targeted measurements for H1-H6
    evasion_sev_by_mod: dict[str, list[float]] = {"text": [], "image": [], "tabular": []}
    advtrain_clean_drop: dict[str, list[float]] = {"image": [], "tabular_mlp": []}
    preproc_drop_under_adaptive: list[dict[str, float]] = []
    cross_defence_vals: list[dict[str, float]] = []
    tree_vs_mlp: dict[str, list[float]] = {"xgb_small": [], "mlp_small": [], "xgb_constrained": []}
    bandit_savings: list[float] = []

    for spec in specs:
        mod = spec["modality"]
        ds_name = spec["dataset"]
        m_name = spec["model"]
        clean_list, worst_list = [], []

        for seed in seeds:
            set_global_seed(seed)
            dcfg = DataConfig(
                name=ds_name,
                modality=mod,
                max_train_samples=spec["n_tr"],
                max_test_samples=spec["n_te"],
                allow_download=False,
            )
            mcfg = ModelConfig(
                name=m_name,
                epochs=spec["epochs"],
                batch_size=24,
                learning_rate=spec["lr"],
                n_estimators=40,
                max_depth=4,
            )
            ds = load_dataset(dcfg, seed=seed)
            target = train_model(ds, mcfg, seed=seed, device=device)
            clean_m = evaluate_target(target, ds.X_test, ds.y_test, ds.primary_metric)
            clean_list.append(clean_m["primary"])

            cfg_hash = compute_config_hash({"spec": spec, "mode": mode})
            run_id = new_run_id(f"paper_{ds_name}_{m_name}_s{seed}")
            store.log_run(
                run_id=run_id,
                config_hash=cfg_hash,
                experiment_name="paper_matrix",
                stage="experiment",
                mode=mode,
                modality=mod,
                dataset=ds_name,
                model_name=m_name,
                seed=seed,
                primary_metric=ds.primary_metric,
                clean_score=clean_m["primary"],
                clean_accuracy=clean_m["accuracy"],
                macro_f1=clean_m["macro_f1"],
                latency_ms=clean_m["latency_ms_per_sample"],
                config_dict={"spec": spec, "mode": mode, "seed": seed},
                library_versions=lib_versions,
                sync_parquet=False,
            )

            atk_list = (
                ["textfooler", "deepwordbug", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]
                if mod == "text"
                else ["fgsm", "square", "hopskipjump", "corruption_suite", "distribution_shift", "label_flip", "backdoor"]
            )
            findings = evaluate_attack_portfolio(
                target,
                ds,
                attacks=atk_list,
                epsilons=[0.15] if mode == "fast" else None,
                max_queries=200 if mode == "fast" else 400,
                seed=seed,
                device=device,
                model_config=mcfg,
            )
            persist_findings(
                store,
                run_id=run_id,
                config_hash=cfg_hash,
                modality=mod,
                dataset_name=ds_name,
                model_name=m_name,
                seed=seed,
                findings=findings,
                lib_versions=lib_versions,
            )
            for f in findings:
                f["modality"] = mod
                f["dataset"] = ds_name
                f["model"] = m_name
                f["seed"] = seed
            all_findings.extend(findings)

            ok_f = [f for f in findings if f["status"] == "ok"]
            worst = max((float(f["severity_score"]) for f in ok_f), default=0.0)
            worst_list.append(worst)

            # H1: evasion severity at equal visibility proxy (eps=0.15)
            ev_f = [float(f["severity_score"]) for f in ok_f if f["family"] == "evasion"]
            if ev_f:
                evasion_sev_by_mod[mod].append(float(max(ev_f)))

            # H2: Adv training clean accuracy drop (image ResNet vs tabular MLP)
            if (mod == "image" and m_name == "resnet18") or (mod == "tabular" and m_name == "mlp"):
                adv_t = compose_defences(["adversarial_training"], target, ds, seed=seed, device=device)
                adv_clean = evaluate_target(adv_t, ds.X_test, ds.y_test, ds.primary_metric)["primary"]
                drop = float(clean_m["primary"] - adv_clean)
                key = "image" if mod == "image" else "tabular_mlp"
                advtrain_clean_drop[key].append(drop)

            # H3: Preprocessing control under adaptive BPDA
            if mod == "tabular" and m_name == "mlp":
                sp = run_selfplay_arena(
                    target, ds, rounds=2, epsilon=0.18, seed=seed, device=device,
                    defence_schedule=["none", "input_preprocessing"],
                )
                r2 = [r for r in sp["records"] if r["round_num"] == 2]
                std_r = next((r for r in r2 if not r["adaptive"]), None)
                adp_r = next((r for r in r2 if r["adaptive"]), None)
                if std_r and adp_r:
                    preproc_drop_under_adaptive.append(
                        {"non_adaptive_sev": std_r["severity_score"], "adaptive_sev": adp_r["severity_score"]}
                    )

            # H4: Cross-defence protection (evasion defence vs poisoning and vice versa)
            if mod == "tabular" and m_name == "logreg" and seed == 42:
                ev_def = compose_defences(["randomized_smoothing"], target, ds, seed=seed, device=device)
                p_res_ev = get_attack("label_flip").run(ev_def, ds, AttackBudget(epsilon=0.10, seed=seed, extra={"model_config": mcfg}))
                p_def = compose_defences(["loss_poison_filter"], target, ds, seed=seed, device=device)
                e_res_pd = get_attack("fgsm").run(p_def, ds, AttackBudget(epsilon=0.15, seed=seed))
                cross_defence_vals.append(
                    {
                        "evasion_def_vs_poison_sev": compute_severity(p_res_ev).score,
                        "poison_def_vs_evasion_sev": compute_severity(e_res_pd).score,
                    }
                )

            # H5: GBDT vs MLP under small-budget vs constraint-aware attack
            if mod == "tabular" and ds_name == "adult":
                if m_name == "xgboost":
                    sm = get_attack("square").run(target, ds, AttackBudget(epsilon=0.05, max_queries=150, steps=4, seed=seed))
                    ca = get_attack("hopskipjump").run(target, ds, AttackBudget(epsilon=0.30, max_queries=250, steps=8, seed=seed))
                    tree_vs_mlp["xgb_small"].append(compute_severity(sm).score)
                    tree_vs_mlp["xgb_constrained"].append(compute_severity(ca).score)
                elif m_name == "mlp":
                    sm = get_attack("fgsm").run(target, ds, AttackBudget(epsilon=0.05, max_queries=150, seed=seed))
                    tree_vs_mlp["mlp_small"].append(compute_severity(sm).score)

            # H6: UCB Bandit vs Round-Robin query savings
            if mod == "tabular" and m_name == "logreg":
                arms = default_arms_for_modality(mod)
                target.reset_queries()
                ucb = UCBBanditSearch(arms=arms, query_budget=700, seed=seed).run(target, ds)
                target.reset_queries()
                rr = run_round_robin_baseline(target, ds, arms=arms, query_budget=700, seed=seed)
                ref = 0.95 * max(ucb["best_severity"], rr["best_severity"], 0.1)
                qu = queries_to_reach_fraction(ucb["history"], ref)
                qr = queries_to_reach_fraction(rr["history"], ref)
                if qu and qr and qr > 0:
                    bandit_savings.append(float((qr - qu) / qr))

        clean_ci = bootstrap_ci(clean_list, unit="seeds", n_boot=400, seed=42)
        sev_ci = bootstrap_ci(worst_list, unit="seeds", n_boot=400, seed=42)
        summary_rows.append(
            {
                "modality": mod,
                "dataset": ds_name,
                "model": m_name,
                "n_seeds": len(seeds),
                "mean_clean": clean_ci["mean"],
                "clean_ci_low": clean_ci["ci_low"],
                "clean_ci_high": clean_ci["ci_high"],
                "mean_severity": sev_ci["mean"],
                "sev_ci_low": sev_ci["ci_low"],
                "sev_ci_high": sev_ci["ci_high"],
                "ci_unit": "seeds",
            }
        )

    store.sync_all_parquet()

    # Evaluate H1-H6 honestly (accept / reject strictly from observed data)
    h1_text = float(np.mean(evasion_sev_by_mod["text"])) if evasion_sev_by_mod["text"] else 0.0
    h1_img = float(np.mean(evasion_sev_by_mod["image"])) if evasion_sev_by_mod["image"] else 0.0
    h1_tab = float(np.mean(evasion_sev_by_mod["tabular"])) if evasion_sev_by_mod["tabular"] else 0.0

    h2_img = float(np.mean(advtrain_clean_drop["image"])) if advtrain_clean_drop["image"] else 0.0
    h2_tab = float(np.mean(advtrain_clean_drop["tabular_mlp"])) if advtrain_clean_drop["tabular_mlp"] else 0.0

    h3_std = float(np.mean([x["non_adaptive_sev"] for x in preproc_drop_under_adaptive])) if preproc_drop_under_adaptive else 0.0
    h3_adp = float(np.mean([x["adaptive_sev"] for x in preproc_drop_under_adaptive])) if preproc_drop_under_adaptive else 0.0

    h4_ev_vs_p = float(np.mean([x["evasion_def_vs_poison_sev"] for x in cross_defence_vals])) if cross_defence_vals else 0.0
    h4_p_vs_ev = float(np.mean([x["poison_def_vs_evasion_sev"] for x in cross_defence_vals])) if cross_defence_vals else 0.0

    h5_xgb_sm = float(np.mean(tree_vs_mlp["xgb_small"])) if tree_vs_mlp["xgb_small"] else 0.0
    h5_mlp_sm = float(np.mean(tree_vs_mlp["mlp_small"])) if tree_vs_mlp["mlp_small"] else 0.0
    h5_xgb_con = float(np.mean(tree_vs_mlp["xgb_constrained"])) if tree_vs_mlp["xgb_constrained"] else 0.0

    h6_save = float(np.mean(bandit_savings)) if bandit_savings else 0.0

    hypotheses = [
        {
            "id": "H1",
            "statement": "Text models have the highest evasion severity at equal visibility.",
            "verdict": "ACCEPT" if (h1_text > h1_img and h1_text > h1_tab) else "REJECT",
            "evidence": f"text={h1_text:.2f}, image={h1_img:.2f}, tabular={h1_tab:.2f}",
        },
        {
            "id": "H2",
            "statement": "Adversarial training costs more clean accuracy on images than on tabular MLPs.",
            "verdict": "ACCEPT" if h2_img > h2_tab else "REJECT",
            "evidence": f"image_clean_drop={h2_img:.4f}, tabular_mlp_clean_drop={h2_tab:.4f}",
        },
        {
            "id": "H3",
            "statement": "Input preprocessing loses most of its benefit under adaptive attack.",
            "verdict": "ACCEPT" if h3_adp > h3_std else "REJECT",
            "evidence": f"non_adaptive_sev={h3_std:.2f}, adaptive_bpda_sev={h3_adp:.2f}",
        },
        {
            "id": "H4",
            "statement": "Evasion defences give little protection against poisoning and vice versa.",
            "verdict": "ACCEPT" if (h4_ev_vs_p >= 2.0 and h4_p_vs_ev >= 2.0) else "REJECT",
            "evidence": f"evasion_def_vs_poison_sev={h4_ev_vs_p:.2f}, poison_def_vs_evasion_sev={h4_p_vs_ev:.2f}",
        },
        {
            "id": "H5",
            "statement": "GBDTs resist small-budget attacks better than MLP but fall to constraint-aware attacks.",
            "verdict": "ACCEPT" if (h5_xgb_sm <= h5_mlp_sm and h5_xgb_con > h5_xgb_sm) else "REJECT",
            "evidence": f"xgb_small={h5_xgb_sm:.2f}, mlp_small={h5_mlp_sm:.2f}, xgb_constrained={h5_xgb_con:.2f}",
        },
        {
            "id": "H6",
            "statement": "UCB bandit reaches 95% of worst-case severity with >=40% fewer queries than fixed suite.",
            "verdict": "ACCEPT" if h6_save >= 0.40 else "REJECT",
            "evidence": f"mean_query_reduction={h6_save * 100:.1f}%",
        },
    ]

    df_sum = pd.DataFrame(summary_rows)
    csv_path = out_dir / "results_summary.csv"
    tex_path = out_dir / "results_summary.tex"
    df_sum.to_csv(csv_path, index=False)
    tex_path.write_text(df_sum.to_latex(index=False, float_format="%.3f"), encoding="utf-8")

    hyp_path = out_dir / "hypotheses.json"
    hyp_payload = {"mode": mode, "seeds": seeds, "bootstrap_unit": "seeds", "hypotheses": hypotheses}
    hyp_path.write_text(json.dumps(hyp_payload, indent=2), encoding="utf-8")

    nb_path = out_dir / "arena_analysis.ipynb"
    _build_notebook(nb_path, csv_path, hyp_path)

    # Generate one combined summary report
    generate_full_report(
        out_dir=out_dir / "summary_report",
        model_name="cross_modality_matrix",
        dataset_name="all_modalities",
        modality="mixed",
        primary_metric="primary",
        clean_metric=float(df_sum["mean_clean"].mean()),
        config_hash=compute_config_hash({"mode": mode, "specs": specs}),
        findings=[f for f in all_findings if f.get("seed") == 42][:30],
        library_versions=lib_versions,
    )
    print(f"Saved: {csv_path}, {tex_path}, {hyp_path}, {nb_path}")
    for h in hypotheses:
        print(f"  [{h['verdict']}] {h['id']}: {h['evidence']}")
    return {"summary_csv": str(csv_path), "latex": str(tex_path), "hypotheses": hypotheses, "notebook": str(nb_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ARENA cross-modality experiment matrix.")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/paper"))
    args = parser.parse_args()
    run_all_experiments(mode=args.mode, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
