"""Phase J2/J3: paper figures (PDF + PNG) and tables (LaTeX + CSV) from stored results only.

`arena paper-assets --run <run dir> --out outputs/paper_v2` writes <out>/figures and <out>/tables, and
<out>/paper_run.tex with macros naming the run that fed the paper, so paper/main.tex states whether
its numbers come from the exploratory fast run or the confirmatory full run. Nothing is typed by hand.

Figures: severity heatmap (family x model, per modality), anytime curves per strategy, scan fidelity
(tau vs budget with CIs), Pareto fronts (robust vs clean accuracy, latency as colour), self-play
severity per round, poisoning resistance (minimum backdoor rate reaching 50% ASR).
Tables: clean vs published, hypotheses H1-H8 (raw and Holm-adjusted), bandit strategies, fidelity,
CI-gate errors, tool baselines, ablations.

DECISIONS
* Pareto fronts and per-round self-play come from `EvolutionaryDefenceSearch` and
  `run_selfplay_arena` on two retrainable targets (Fashion-MNIST ResNet-18, Adult MLP) and seeds 0-2,
  cached per (target, seed) in <run>/arena_runs/ so the step resumes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from arena.experiments import load_units, write_table

ARENA_TARGETS = [{"modality": "image", "dataset": "fashion_mnist", "model": "resnet18"},
                 {"modality": "tabular", "dataset": "adult", "model": "mlp"}]


def arena_runs(run: Path, mode: str, seeds: tuple[int, ...] = (0, 1, 2)) -> list[dict[str, Any]]:
    """Defence search + 3-round self-play per target and seed, cached as JSON (resumable)."""
    from arena.ablations import _target
    from arena.search.evolution import EvolutionaryDefenceSearch
    from arena.search.selfplay import run_selfplay_arena

    cache = run / "arena_runs"
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for spec in ARENA_TARGETS:
        eps = 8 / 255 if spec["modality"] == "image" else 0.3
        for seed in seeds:
            f = cache / f"{spec['dataset']}_{spec['model']}_s{seed}.json"
            if not f.exists():
                c = _target(spec, seed, mode)
                evo = EvolutionaryDefenceSearch(population_size=6, generations=3, seed=seed, epsilon=eps).run(c.target, c.ds)
                sp = run_selfplay_arena(c.target, c.ds, rounds=3, epsilon=eps, seed=seed)
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps({"spec": spec, "seed": seed, "evo": evo, "selfplay": sp}, default=str), encoding="utf-8")
                tmp.replace(f)
                print(f"[assets] arena run {f.name}", flush=True)
            out.append(json.loads(f.read_text(encoding="utf-8")))
    return out


def plot_pareto(runs: list[dict[str, Any]], out_stem: Path) -> None:
    from arena.report.plots import paper_style, plt, save_figure

    paper_style()
    fig, axes = plt.subplots(1, len(ARENA_TARGETS), figsize=(3.3 * len(ARENA_TARGETS), 2.5), squeeze=False)
    sc = None
    for ax, spec in zip(axes[0], ARENA_TARGETS):
        rows = [dict(c, seed=r["seed"]) for r in runs if r["spec"] == spec for c in r["evo"]["candidates"]]
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        sc = ax.scatter(df.clean_accuracy, df.robust_accuracy, c=np.log10(df.latency_ms.clip(lower=1e-3)), cmap="cividis",
                        s=14, edgecolor="black", linewidth=0.3)
        front = df[df.is_pareto]  # optimal within its seed on clean, robust AND latency, so no 2-D line joins them
        ax.scatter(front.clean_accuracy, front.robust_accuracy, s=40, facecolor="none", edgecolor="#D55E00", linewidth=0.9,
                   label="Pareto-optimal (per seed)")
        ax.set_title(f"{spec['dataset']} / {spec['model']}", loc="left")
        ax.set_xlabel("clean accuracy")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    axes[0][0].set_ylabel("robust accuracy")
    if sc is not None:
        fig.colorbar(sc, ax=axes[0].tolist(), label="log10 latency (ms/sample)", shrink=0.85)
    save_figure(fig, out_stem)


def plot_selfplay(runs: list[dict[str, Any]], out_stem: Path) -> pd.DataFrame:
    from arena.report.plots import OKABE_ITO, paper_style, plt, save_figure

    paper_style()
    recs = [dict(x, dataset=r["spec"]["dataset"], model=r["spec"]["model"], seed=r["seed"])
            for r in runs for x in r["selfplay"]["records"]]
    df = pd.DataFrame(recs)
    agg = df.groupby(["dataset", "model", "round_num", "defence_name", "adaptive"]).severity_score.agg(["mean", "std"]).reset_index()
    fig, axes = plt.subplots(1, len(ARENA_TARGETS), figsize=(3.3 * len(ARENA_TARGETS), 2.3), squeeze=False, sharey=True)
    for ax, spec in zip(axes[0], ARENA_TARGETS):
        g = agg[(agg.dataset == spec["dataset"]) & (agg.model == spec["model"])]
        for k, (adaptive, lab) in enumerate(((False, "standard attack"), (True, "adaptive (BPDA/EOT)"))):
            h = g[g.adaptive == adaptive]
            ax.errorbar(h.round_num + (0.08 if adaptive else 0), h["mean"], yerr=h["std"].fillna(0), marker="os"[k],
                        capsize=2, linestyle="-" if adaptive else "--", color=OKABE_ITO[k], label=lab)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels([g[g.round_num == r].defence_name.iloc[0].replace("adversarial_training", "AT")
                            .replace("randomized_smoothing", "smooth").replace("input_preprocessing", "prep")
                            if (g.round_num == r).any() else str(r) for r in (1, 2, 3)], fontsize=6)
        ax.set_title(f"{spec['dataset']} / {spec['model']}", loc="left")
        ax.set_ylim(0, 10)
    axes[0][0].set_ylabel("ML-Severity")
    axes[0][-1].legend(frameon=False)
    save_figure(fig, out_stem)
    return agg


def plot_poisoning(pr: pd.DataFrame, out_stem: Path) -> None:
    from arena.report.plots import paper_style, plt, save_figure

    paper_style()
    pr = pr.sort_values(["modality", "median_min_rate"])
    fig, ax = plt.subplots(figsize=(3.4, 0.22 * len(pr) + 0.8))
    y = np.arange(len(pr))
    finite = np.isfinite(pr.median_min_rate.to_numpy())
    vals = np.where(finite, pr.median_min_rate, pr.max_rate_tested)
    ax.barh(y, vals * 100, color=np.where(finite, "#0072B2", "#BBBBBB"), hatch=None)
    for i, (f, v) in enumerate(zip(finite, vals)):
        if not f:
            ax.text(v * 100 * 1.1, i, "> max tested", va="center", fontsize=6)
    if "median_min_rate_gain" in pr:  # secondary (post hoc): corrected for the trigger's effect on a clean model
        gain = pr.median_min_rate_gain.to_numpy(float)
        ok = np.isfinite(gain)
        ax.plot(gain[ok] * 100, y[ok], "D", color="#D55E00", markersize=3.5, label="baseline-corrected")
        for i in np.flatnonzero(~ok & finite):
            ax.text(vals[i] * 100 * 1.15, i, "corrected: > max tested", va="center", fontsize=6, color="#D55E00")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.set_yticks(y, [f"{d}/{m}".replace("zoo:", "") for d, m in zip(pr.dataset, pr.model)])
    ax.set_xscale("log")
    ax.set_xlabel("min. poisoning rate for 50% ASR (%)")
    save_figure(fig, out_stem)


def hypotheses_table(hyp: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for h in hyp["hypotheses"]:
        rows.append({"H": h["id"], "verdict": h["verdict"], "verdict (Holm)": h.get("verdict_holm", "--"),
                     "effect": h.get("effect"), "CI low": h.get("ci_low"), "CI high": h.get("ci_high"),
                     "threshold": h.get("threshold", "--"), "p": h.get("p_value"), "p (Holm)": h.get("p_holm"),
                     "n": h.get("n_seeds", h.get("n_models"))})
    return pd.DataFrame(rows)


def clean_vs_published(run: Path, zoo_csv: Path) -> pd.DataFrame:
    parts = []
    if (run / "results_summary.csv").exists():
        s = pd.read_csv(run / "results_summary.csv")
        s = s[s.published.notna()] if "published" in s else s.iloc[0:0]
        parts.append(pd.DataFrame({"model": s.model, "dataset": s.dataset, "source": "this run (mean over seeds)",
                                   "n_test": np.nan, "clean": s.clean_mean, "published": s.published,
                                   "gap": s.clean_mean - s.published}))
    if zoo_csv.exists():
        z = pd.read_csv(zoo_csv)
        z = z[z.status == "ok"]
        parts.append(pd.DataFrame({"model": "zoo:" + z.model, "dataset": z.dataset, "source": "zoo check (fixed subset)",
                                   "n_test": z.n_test, "clean": z.clean_accuracy, "published": z.published_clean,
                                   "gap": z.gap}))
    return pd.concat(parts, ignore_index=True).drop_duplicates(["model", "dataset", "source"]) if parts else pd.DataFrame()


def build(run: str | Path, out: str | Path = "outputs/paper_v2", mode: str = "fast", with_arena_runs: bool = True) -> list[Path]:
    run, out = Path(run), Path(out)
    figs, tabs = out / "figures", out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    made = []
    for name in ("severity_heatmap", "anytime", "fidelity_tau"):  # produced by `arena reproduce`
        for ext in (".pdf", ".png"):
            src = run / "figures" / f"{name}{ext}"
            if src.exists() and src.resolve() != (figs / src.name).resolve():
                shutil.copyfile(src, figs / src.name)
                made.append(figs / src.name)
    for name in ("family_matrix", "model_rankings", "poisoning_resistance", "sensitivity_summary", "bandit_strategies",
                 "fidelity", "gate_errors"):
        for ext in (".csv", ".tex"):
            src = run / "tables" / f"{name}{ext}"
            if src.exists() and src.resolve() != (tabs / src.name).resolve():
                shutil.copyfile(src, tabs / src.name)
    if (run / "tables" / "poisoning_resistance.csv").exists():
        plot_poisoning(pd.read_csv(run / "tables" / "poisoning_resistance.csv"), figs / "poisoning_resistance")
    if (run / "hypotheses.json").exists():
        hyp = json.loads((run / "hypotheses.json").read_text(encoding="utf-8"))
        write_table(hypotheses_table(hyp), tabs / "hypotheses", "%.4g")
    write_table(clean_vs_published(run, out / "tables" / "clean_vs_published.csv"), tabs / "clean_vs_published_all", "%.4f")
    base = out / "baselines" / "tool_comparison.csv"
    if base.exists():
        shutil.copyfile(base, tabs / "tool_comparison.csv")
        shutil.copyfile(base.with_suffix(".tex"), tabs / "tool_comparison.tex")
    abl = out / "ablations"
    for f in sorted(abl.glob("*.tex")) if abl.exists() else []:
        shutil.copyfile(f, tabs / f"ablation_{f.name}")
    if with_arena_runs:
        runs = arena_runs(run, mode)
        plot_pareto(runs, figs / "pareto")
        write_table(plot_selfplay(runs, figs / "selfplay"), tabs / "selfplay_rounds", "%.3f")
    from arena.artifact import write_artifact_info

    write_artifact_info(run, out)
    results_macros(run, out / "results_macros.tex")
    label = "exploratory CPU fast-mode run" if mode == "fast" else "confirmatory full-mode run"
    run_tex = run.as_posix().replace("_", r"\_")
    (out / "paper_run.tex").write_text(
        "% Generated by `arena paper-assets`; do not edit.\n"
        + r"\newcommand{\paperrun}{" + label + "}\n"
        + r"\newcommand{\paperrundir}{\texttt{" + run_tex + "}}\n", encoding="utf-8")
    return made


_WORDS = {"1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight"}


def _macro(name: str, value: Any) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        text = "--"
    elif isinstance(value, float):
        text = f"{value + 0.0:.3g}"  # + 0.0 turns -0.0 into 0
    else:
        text = str(value).replace("_", r"\_").replace("%", r"\%")
    return "\\newcommand{\\" + name + "}{" + text + "}\n"


_NAMES = {"fashion_mnist": "Fashion", "cifar10": "Cifar", "gtsrb": "Gtsrb"}
_SIZES = {8: "Eight", 32: "ThirtyTwo", 128: "OneTwentyEight"}
_MAX_NAMES = {"ucb_max": "UcbMax", "threshold_ascent": "Threshold", "successive_halving_max": "Halving"}


def _breakdown_macros(run: Path, out: Path) -> list[str]:
    """Per-dataset parts of the pooled hypothesis statistics and the ablation / tool numbers cited in the prose."""
    lines: list[str] = []
    if (run / "units").exists():
        g: dict[str, dict[str, list[np.ndarray]]] = {}
        for u in load_units(run):
            for c in u.get("collect", []):
                a = np.asarray(c["data"], float)
                if a.size:
                    g.setdefault(c["key"], {}).setdefault(u["spec"]["dataset"], []).append(a)

        def mean(key: str, ds: str | None = None) -> np.ndarray:
            """Mean over runs of the per-run means (the point estimate of the hierarchical bootstrap)."""
            return np.mean([np.nanmean(a.reshape(len(a), -1), axis=0) for d, v in g[key].items() if ds in (None, d) for a in v], axis=0)

        for mod in ("text", "image", "tabular"):
            if f"h1|{mod}" in g:
                lines.append(_macro("hOne" + mod.title(), float(mean(f"h1|{mod}")[0])))
        if "h2|tabular" in g:
            lines.append(_macro("hTwoTabular", round(float(mean("h2|tabular")[0]), 3)))
        for ds, nm in _NAMES.items():
            if ds in g.get("h2|image", {}):
                lines.append(_macro("hTwo" + nm, round(float(mean("h2|image", ds)[0]), 3)))
            if ds in g.get("h3", {}):
                lines += [_macro(f"hThree{nm}{k}", round(float(v), 3))
                          for k, v in zip(("Base", "Oblivious", "Adaptive"), mean("h3", ds))]
        bandit = [u["extra"]["bandit"]["runs"] for u in load_units(run, "bandit")]
        if bandit:
            runs = [r for b in bandit for r in b]
            lines += [_macro("hSixTargets", len(bandit)), _macro("hSixRuns", len(runs)),
                      _macro("hSixCensUcb", sum(r["ucb_censored"] for r in runs)),
                      _macro("hSixCensRr", sum(r["rr_censored"] for r in runs))]
    gate = run / "tables" / "gate_errors.csv"
    if gate.exists():
        d = pd.read_csv(gate)
        d = d[(d.scope == "all") & (d.budget_frac == 0.10) & (d.strategy != "round_robin")]
        if len(d):
            lines += [_macro("gateFalsePass", float(d.false_pass_rate.iloc[0])), _macro("gateRefHigh", int(d.n_ref_high.iloc[0]))]
    abl = out / "ablations"
    if (abl / "batch_size.csv").exists():
        for x in pd.read_csv(abl / "batch_size.csv").itertuples():
            if x.batch_size in _SIZES:
                nm = x.modality.title() + _SIZES[x.batch_size]
                lines += [_macro("ablBatch" + nm, float(x.mean_auc)), _macro("ablCens" + nm, float(x.censored_frac))]
    if (abl / "eps_dimension.csv").exists():
        lines += [_macro(f"ablEps{x.modality.title()}{'With' if x.arm_set == 'attack_x_epsilon' else 'Without'}", float(x.mean_auc))
                  for x in pd.read_csv(abl / "eps_dimension.csv").itertuples()]
    if (abl / "at_method.csv").exists():
        lines += [_macro(f"ablAt{x.modality.title()}{'Rs' if x.method == 'fgsm_rs' else 'Pgd'}", float(x.pgd_robust_accuracy))
                  for x in pd.read_csv(abl / "at_method.csv").itertuples()]
    if (abl / "selfplay_rounds.csv").exists():
        lines += [_macro(f"ablPlay{x.modality.title()}{_WORDS[str(x.rounds)]}", float(x.final_severity))
                  for x in pd.read_csv(abl / "selfplay_rounds.csv").itertuples()]
    if (out / "baselines" / "tool_comparison.csv").exists():
        t = pd.read_csv(out / "baselines" / "tool_comparison.csv")
        a, art = t[t.tool == "ARENA"], t[(t.tool == "ART-only") & t.worst_severity.notna()]
        lines += [_macro("toolArenaFindings", int(a.n_findings.sum())), _macro("toolArenaValid", int(a.n_constraint_valid.sum())),
                  _macro("toolArtModels", len(art)), _macro("toolArtWorst", float(art.worst_severity.max())),
                  _macro("toolArtFindings", int(art.n_findings.sum())), _macro("toolArtValid", int(art.n_constraint_valid.sum())),
                  _macro("toolArtValidSuccess", float(100 * art.worst_valid_success_rate.max()))]
    return lines


def results_macros(run: Path, out_tex: Path) -> Path:
    """LaTeX macros for every hypothesis verdict/effect/CI/p and key study numbers (no hand-typed numbers)."""
    lines = ["% Generated by `arena paper-assets` from " + run.as_posix() + "; do not edit.\n"]
    hyp_path = run / "hypotheses.json"
    if hyp_path.exists():
        hyp = json.loads(hyp_path.read_text(encoding="utf-8"))
        for h in hyp["hypotheses"]:
            k = "hyp" + "".join(_WORDS.get(c, c.upper()) for c in h["id"][1:])
            lines += [_macro(k + "Verdict", h["verdict"]), _macro(k + "Holm", h.get("verdict_holm")),
                      _macro(k + "Effect", h.get("effect")), _macro(k + "Low", h.get("ci_low")),
                      _macro(k + "High", h.get("ci_high")), _macro(k + "P", h.get("p_value")),
                      _macro(k + "N", h.get("n_seeds", h.get("n_models")))]
            sec = h.get("secondary")
            if sec:
                lines += [_macro(k + "Pooled", sec["pooled_reduction"]["estimate"]),
                          _macro(k + "PooledLow", sec["pooled_reduction"]["ci_low"]),
                          _macro(k + "PooledHigh", sec["pooled_reduction"]["ci_high"]),
                          _macro(k + "WinRate", sec["win_rate"]), _macro(k + "Pilot", sec["mean_per_run_ratio_pilot_statistic"])]
            if h["id"] == "H7" and h.get("best_strategy"):
                lines.append(_macro("hypSevenStrategy", h["best_strategy"]))
                lines += [_macro("hypSeven" + _MAX_NAMES[s], v["pooled_reduction"])
                          for s, v in h.get("per_strategy", {}).items() if s in _MAX_NAMES]
            if h["id"] == "H8" and h.get("strategy"):
                lines.append(_macro("hypEightStrategy", h["strategy"]))
        lines.append(_macro("nUnits", hyp.get("n_units")))
    pr = run / "tables" / "poisoning_resistance.csv"
    if pr.exists():
        d = pd.read_csv(pr)
        lines.append(_macro("poisonModels", len(d)))
        if "trigger_only_asr" in d:
            lines.append(_macro("poisonTriggerOnly", int((d.trigger_only_asr >= d.asr_threshold).sum())))
            lines.append(_macro("poisonGainCensored", int((~np.isfinite(d.median_min_rate_gain)).sum())))
        lines.append(_macro("poisonCensored", int((~np.isfinite(d.median_min_rate)).sum())))
    fid = run / "tables" / "fidelity.csv"
    if fid.exists():
        f = pd.read_csv(fid)
        part = f[(f.scope != "all") & (f.budget_frac == 0.10) & (f.strategy != "round_robin")]
        for x in part.itertuples():  # per-modality parts of H8
            nm = "fidTen" + x.scope.title()
            lines += [_macro(nm, x.kendall_tau), _macro(nm + "Low", x.tau_ci_low), _macro(nm + "High", x.tau_ci_high)]
        f = f[f.scope == "all"]
        for frac, name in ((0.01, "One"), (0.05, "Five"), (0.10, "Ten"), (0.25, "TwentyFive")):
            g = f[f.budget_frac == frac]
            if len(g):
                best = g.sort_values("kendall_tau", ascending=False).iloc[0]
                lines += [_macro("fidTau" + name, best.kendall_tau), _macro("fidFalsePass" + name, best.false_pass_rate)]
        lines.append(_macro("fidModels", int(f.n_models.max()) if len(f) else None))
    lines += _breakdown_macros(run, out_tex.parent)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("".join(lines), encoding="utf-8")
    return out_tex
