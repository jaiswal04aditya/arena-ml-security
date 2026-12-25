"""ARENA command-line interface (train, attack, defend, arena, scan, report, dashboard, reproduce)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from arena import BANNER, DECISIONS, __version__
from arena.core.config import load_config
from arena.core.runner import run_train

for _stream in (sys.stdout, sys.stderr):  # a Windows pipe or log file is often cp1252; show "?" instead of crashing
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

HELP_TEXT = f"""ARENA v{__version__} - Automated Red/Blue Evaluation Arena for ML Models ("pytest for ML security").

RESPONSIBLE USE: Implements only published adversarial ML attacks and defences
for offline defensive evaluation of authorized/public classifiers.

QUICKSTART (Fresh clone -> first report):
  1. pip install -e ".[dev]"
  2. arena train --config configs/tabular_adult.yaml --fast
  3. arena attack --config configs/tabular_adult.yaml --fast
  4. arena arena --config configs/tabular_adult.yaml --fast
  5. arena reproduce --paper

{DECISIONS}
"""

app = typer.Typer(
    name="arena",
    help=HELP_TEXT,
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _print_banner() -> None:
    console.print(Panel(BANNER, border_style="cyan", expand=False))


def _usage_error(message: str) -> typer.Exit:
    """Print a one-line error; exit code 2 keeps "bad input" apart from "gate failed" (1)."""
    console.print(f"[red]Error:[/red] {escape(message)}")
    return typer.Exit(code=2)


@app.command("train")
def cmd_train(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    fast: bool = typer.Option(False, "--fast", help="Use fast laptop CPU settings."),
    full: bool = typer.Option(False, "--full", help="Use full paper-protocol settings."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Run a single seed override."),
    no_save: bool = typer.Option(False, "--no-save", help="Do not persist trained model weights."),
) -> None:
    """Train baseline classifier(s) across configured seeds and store results."""
    _print_banner()
    mode = "full" if full else ("fast" if fast else None)
    cfg = load_config(config, mode_override=mode)
    results = run_train(cfg, save_model=not no_save, single_seed=seed)

    table = Table(title=f"Baseline Training Summary ({cfg.data.name} / {cfg.model.name})")
    table.add_column("Seed", justify="right")
    table.add_column("Metric")
    table.add_column("Primary", justify="right")
    table.add_column("Accuracy", justify="right")
    table.add_column("Macro-F1", justify="right")
    table.add_column("Latency ms", justify="right")
    table.add_column("Config Hash")

    for r in results:
        m = r["metrics"]
        table.add_row(
            str(r["seed"]),
            r["primary_metric"],
            f"{m['primary']:.4f}",
            f"{m['accuracy']:.4f}",
            f"{m['macro_f1']:.4f}",
            f"{m['latency_ms_per_sample']:.4f}",
            r["config_hash"],
        )
    console.print(table)


@app.command("attack")
def cmd_attack(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    fast: bool = typer.Option(False, "--fast", help="Use fast laptop CPU settings."),
    full: bool = typer.Option(False, "--full", help="Use full paper-protocol settings."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Single seed override."),
) -> None:
    """Run full threat portfolio (evasion, corruption, shift, poisoning) and generate reports."""
    from arena.scanner import run_attack_pipeline

    _print_banner()
    mode = "full" if full else ("fast" if fast else None)
    cfg = load_config(config, mode_override=mode)
    out = run_attack_pipeline(cfg, seed=seed)

    table = Table(title=f"Threat Portfolio Findings ({cfg.data.name} / {cfg.model.name})")
    table.add_column("Attack")
    table.add_column("Family")
    table.add_column("Eps", justify="right")
    table.add_column("Robust", justify="right")
    table.add_column("I / E (K,C,V)")
    table.add_column("Score", justify="right")
    table.add_column("Band")
    table.add_column("OWASP")

    for f in out["findings"]:
        if f["status"] == "ok":
            comp = f"{f['impact']:.2f}/{f['exploitability']:.2f} ({f['k_score']:.1f},{f['c_score']:.1f},{f['v_score']:.1f})"
            table.add_row(
                f["attack_name"],
                f["family"],
                f"{f['epsilon']:.2f}",
                f"{f['robust_metric']:.3f}",
                comp,
                f"{f['severity_score']:.2f}",
                f["severity_band"].upper(),
                f["owasp_id"][:18],
            )
        else:
            table.add_row(f["attack_name"], f["family"], "-", "-", f"N/A: {f['reason'][:20]}", "0.00", "N/A", f["owasp_id"][:18])
    console.print(table)
    console.print(f"[green]Reports written:[/green] {out['report']['html']} | {out['report']['pdf']} | {out['report']['sarif']}")


@app.command("defend")
def cmd_defend(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    fast: bool = typer.Option(False, "--fast", help="Use fast laptop CPU settings."),
    full: bool = typer.Option(False, "--full", help="Use full paper-protocol settings."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Single seed override."),
) -> None:
    """Run evolutionary defence stack search and output the Pareto front."""
    from arena.core.config import detect_device, set_global_seed
    from arena.data import load_dataset
    from arena.models import train_model
    from arena.report.plots import plot_pareto_front
    from arena.scanner import search_epsilon
    from arena.search import FAST_SQUARE_QUERIES, EvolutionaryDefenceSearch

    _print_banner()
    mode = "full" if full else ("fast" if fast else None)
    cfg = load_config(config, mode_override=mode)
    s = cfg.seeds[0] if seed is None else seed
    set_global_seed(s)
    device = detect_device(cfg.device)
    ds = load_dataset(cfg.data, seed=s)
    target = train_model(ds, cfg.model, seed=s, device=device)
    evo = EvolutionaryDefenceSearch(
        population_size=cfg.search.evo_population,
        generations=cfg.search.evo_generations,
        seed=s,
        epsilon=search_epsilon(cfg),
        square_queries=FAST_SQUARE_QUERIES if cfg.mode == "fast" else 10**6,
    ).run(target, ds, device=device)

    plot_path = Path(cfg.output.reports_dir) / f"pareto_{cfg.data.name}_{cfg.model.name}_s{s}.png"
    plot_pareto_front(evo["candidates"], plot_path)

    table = Table(title=f"Defence Search Pareto Results ({cfg.data.name} / {cfg.model.name})")
    table.add_column("Defence Combo")
    table.add_column("Clean", justify="right")
    table.add_column("Robust", justify="right")
    table.add_column("Trade-Off T", justify="right")
    table.add_column("Latency ms", justify="right")
    table.add_column("Pareto")
    for r in sorted(evo["candidates"], key=lambda x: -x["robust_accuracy"]):
        table.add_row(
            r["defence_combo"],
            f"{r['clean_accuracy']:.4f}",
            f"{r['robust_accuracy']:.4f}",
            f"{r['tradeoff_index']:.2f}",
            f"{r['latency_ms']:.3f}",
            "YES" if r["is_pareto"] else "no",
        )
    console.print(table)
    console.print(f"[cyan]Recommended:[/cyan] {evo['recommended']['defence_combo']} | Plot: {plot_path}")


@app.command("arena")
def cmd_arena(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    fast: bool = typer.Option(False, "--fast", help="Use fast laptop CPU settings."),
    full: bool = typer.Option(False, "--full", help="Use full paper-protocol settings."),
    seed: Optional[int] = typer.Option(None, "--seed", help="Single seed override."),
) -> None:
    """Run full Arena: defence search + 3 adaptive self-play rounds + full report."""
    from arena.scanner import run_defend_and_arena

    _print_banner()
    mode = "full" if full else ("fast" if fast else None)
    cfg = load_config(config, mode_override=mode)
    out = run_defend_and_arena(cfg, seed=seed)

    table = Table(title="Self-Play Adaptive Arena Rounds")
    table.add_column("Round", justify="right")
    table.add_column("Defence")
    table.add_column("Attack")
    table.add_column("Adaptive")
    table.add_column("Clean", justify="right")
    table.add_column("Robust", justify="right")
    table.add_column("Severity", justify="right")
    table.add_column("Band")
    for r in out["selfplay"]["records"]:
        table.add_row(
            str(r["round_num"]),
            r["defence_name"],
            r["attack_name"],
            "YES" if r["adaptive"] else "no",
            f"{r['clean_metric']:.3f}",
            f"{r['robust_metric']:.3f}",
            f"{r['severity_score']:.2f}",
            r["severity_band"].upper(),
        )
    console.print(table)
    console.print(f"[green]Arena report:[/green] {out['report']['html']} | {out['report']['pdf']}")


@app.command("scan")
def cmd_scan(
    model: Path = typer.Option(..., "--model", "-m", help="Path to pickled/joblib model file."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to CSV evaluation dataset."),
    fail_on: str = typer.Option("high", "--fail-on", help="Threshold band: none | low | medium | high | critical."),
    out: Path = typer.Option(Path("outputs/scan"), "--out", "-o", help="Output report directory."),
    target_col: Optional[str] = typer.Option(None, "--target-col", help="Target label column in CSV."),
    immutable: list[str] = typer.Option([], "--immutable", help="Column attacks must not change, e.g. age (repeatable)."),
    rows: int = typer.Option(60, "--rows", min=1, help="Correctly classified rows to attack; raise it for rare classes."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
) -> None:
    """CI-ready ML security scan returning non-zero exit code if findings meet --fail-on."""
    from arena.scanner import ScanInputError, run_ci_scan
    from arena.scoring import normalize_threshold

    _print_banner()
    try:
        fail_on = normalize_threshold(fail_on)
    except ValueError as exc:
        raise _usage_error(str(exc)) from exc
    try:
        res = run_ci_scan(
            model_path=model,
            data_path=data,
            fail_on=fail_on,
            out_dir=out,
            target_col=target_col,
            immutable=immutable,
            seed=seed,
            n_rows=rows,
        )
    except ScanInputError as exc:
        raise _usage_error(str(exc)) from exc
    status_color = "green" if res["passed"] else "red"
    status_text = "PASS" if res["passed"] else "FAIL"
    console.print(
        f"[{status_color}]CI SCAN {status_text}[/{status_color}] | "
        f"Max severity: {res['max_severity']:.2f} ({res['max_band'].upper()}) | "
        f"Threshold: {fail_on.upper()} | Clean: {res['clean_metric']:.4f}"
    )
    console.print(
        f"Reports: JSON={res['report']['json']} | SARIF={res['report']['sarif']} | "
        f"HTML={res['report']['html']} | PDF={res['report']['pdf']} ({res['report']['pdf_engine']})"
    )
    console.print(f"Badge and summary for GitHub: {out / 'badge.svg'} | {out / 'summary.md'}")
    _print_warnings(res["warnings"])
    if not res["passed"]:
        if not res["n_attacks_run"]:
            console.print("[red]No attack ran on this model, so the scan has no result. The gate fails closed.[/red]")
        raise typer.Exit(code=1)


def _print_warnings(warnings: list[str]) -> None:
    for w in warnings:
        console.print(f"[yellow]Note:[/yellow] {escape(w)}")


@app.command("explain")
def cmd_explain(
    model: Path = typer.Option(..., "--model", "-m", help="Path to pickled/joblib model file."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to CSV evaluation dataset."),
    epsilon: float = typer.Option(0.35, "--epsilon", "-e", min=0.001, help="Largest change per feature, in standard deviations."),
    examples: int = typer.Option(5, "--examples", min=1, help="How many fooled rows to show."),
    out: Path = typer.Option(Path("outputs/explain"), "--out", "-o", help="Output directory."),
    target_col: Optional[str] = typer.Option(None, "--target-col", help="Target label column in CSV."),
    immutable: list[str] = typer.Option([], "--immutable", help="Column attacks must not change, e.g. age (repeatable)."),
    rows: int = typer.Option(60, "--rows", min=1, help="Correctly classified rows to attack; raise it for rare classes."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
) -> None:
    """Show the smallest changes found that fool a model. The output contains rows from your CSV."""
    from arena.insight import explain_text, run_explain
    from arena.scanner import ScanInputError

    _print_banner()
    try:
        res = run_explain(model, data, out, target_col=target_col, immutable=immutable, epsilon=epsilon, n_examples=examples, n_rows=rows,
                          seed=seed)
    except ScanInputError as exc:
        raise _usage_error(str(exc)) from exc
    console.print(f"[bold]{res['rows_fooled']} of {res['rows_attacked']}[/bold] correctly classified rows were fooled "
                  f"(at most {epsilon:g} SD per feature)")
    for ex in res["examples"]:
        console.print(f"  row {ex['test_row']}: {escape(explain_text(ex))}")
    if res["weak_features"]:
        console.print("Relied on most: " + ", ".join(f"{escape(f['feature'])} ({f['fooled_rows_using_it']:.0%})" for f in res["weak_features"][:5]))
    console.print("Still correct by strength: " + ", ".join(f"{p['epsilon']:g} SD {p['still_correct']:.0%}" for p in res["robustness_curve"]))
    _print_warnings(res["warnings"])
    console.print(f"Report: {res['html']}")


@app.command("compare")
def cmd_compare(
    model: list[Path] = typer.Option(..., "--model", "-m", help="Model file to compare (repeat the flag)."),
    data: Path = typer.Option(..., "--data", "-d", help="Path to CSV evaluation dataset."),
    baseline: Optional[Path] = typer.Option(None, "--baseline", "-b", help="Current model; fail if another is clearly weaker."),
    max_increase: float = typer.Option(0.5, "--max-increase", min=0.0, help="Severity a model may gain over the baseline."),
    fail_on: str = typer.Option("high", "--fail-on", help="Band that fails a model when no baseline is given."),
    out: Path = typer.Option(Path("outputs/compare"), "--out", "-o", help="Output directory."),
    target_col: Optional[str] = typer.Option(None, "--target-col", help="Target label column in CSV."),
    immutable: list[str] = typer.Option([], "--immutable", help="Column attacks must not change, e.g. age (repeatable)."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
) -> None:
    """Rank models by severity on the same data; exit 1 if one fails the gate or regresses from --baseline."""
    from arena.insight import compare_models
    from arena.scanner import ScanInputError
    from arena.scoring import normalize_threshold

    _print_banner()
    try:
        fail_on = normalize_threshold(fail_on)
    except ValueError as exc:
        raise _usage_error(str(exc)) from exc
    try:
        res = compare_models(list(model), data, out, baseline=baseline, max_increase=max_increase, fail_on=fail_on,
                             target_col=target_col, immutable=immutable, seed=seed)
    except ScanInputError as exc:
        raise _usage_error(str(exc)) from exc
    table = Table(title=f"Least severe first (rule: {res['rule']})")
    for col in ("Model", "Clean", "Max severity", "Band", "Worst attack", *(["vs baseline"] if baseline else []), "Result"):
        table.add_column(col)
    for r in res["models"]:
        table.add_row(escape(r["model"]) + (" (baseline)" if r["is_baseline"] else ""), f"{r['clean']:.4f}", f"{r['max_severity']:.2f}",
                      r["band"], r["worst_attack"] or "-", *([f"{r['change']:+.2f}"] if baseline else []),
                      "[green]PASS[/green]" if r["passed"] else "[red]FAIL[/red]")
    console.print(table)
    for r in res["models"]:
        _print_warnings([f"{r['model']}: {w}" for w in r["warnings"]])
    console.print(f"Summary: {out / 'compare.md'} | {out / 'compare.json'}")
    if not res["passed"]:
        raise typer.Exit(code=1)


@app.command("demo-ci")
def cmd_demo_ci(
    out: Path = typer.Option(Path("outputs/ci_demo"), "--out", help="Directory for demo model & CSV artifacts."),
) -> None:
    """Generate a tiny dataset + weak model + hardened model for testing `arena scan`."""
    from arena.scanner import make_ci_demo_artifacts

    _print_banner()
    paths = make_ci_demo_artifacts(out)
    console.print_json(json.dumps(paths, indent=2))


@app.command("report")
def cmd_report(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML config."),
    fast: bool = typer.Option(False, "--fast", help="Use fast laptop CPU settings."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Report output directory."),
) -> None:
    """Generate JSON, SARIF, HTML, and PDF report from stored results or a fresh fast run."""
    import pandas as pd

    from arena.core.config import collect_library_versions
    from arena.core.results_store import ResultsStore
    from arena.report import generate_full_report
    from arena.scanner import run_attack_pipeline

    _print_banner()
    cfg = load_config(config, mode_override="fast" if fast else None)
    store = ResultsStore(cfg.output.db_path, cfg.output.parquet_dir)
    df = store.read_table("attack_results", config_hash=cfg.config_hash())
    if df.empty:
        out_res = run_attack_pipeline(cfg, out_dir=out)
        console.print(f"[green]Generated fresh report:[/green] {out_res['report']['html']} | {out_res['report']['pdf']}")
        return
    # One report describes one run: rows of older runs or other seeds would appear as duplicates.
    df = df[df["run_id"] == df["run_id"].iloc[-1]]
    findings = [{k: None if pd.isna(v) else v for k, v in row.items()} for row in df.to_dict(orient="records")]
    details = [json.loads(f.pop("details_json") or "{}") for f in findings]
    for f, d in zip(findings, details):
        f["details"] = d
    metric = details[0].get("report_metric") or ("macro_f1" if cfg.data.imbalanced else "accuracy")
    clean_m = details[0].get("report_clean")
    if clean_m is None:
        # Rows stored by older versions: evasion attacks only see initially-correct samples (clean = 1.0),
        # so take the clean score from the families measured on the whole test set.
        whole = df.loc[df["family"] != "evasion", "clean_metric"].dropna()
        clean_m = float(whole.iloc[0]) if len(whole) else 0.0
    rep_dir = out or (Path(cfg.output.reports_dir) / f"{cfg.data.name}_{cfg.model.name}")
    rep = generate_full_report(
        out_dir=rep_dir,
        model_name=cfg.model.name,
        dataset_name=cfg.data.name,
        modality=cfg.data.modality,
        primary_metric=metric,
        clean_metric=clean_m,
        config_hash=cfg.config_hash(),
        findings=findings,
        library_versions=collect_library_versions(),
        impact_weight=cfg.scoring.impact_weight,
        sensitivity_delta=cfg.scoring.sensitivity_delta,
    )
    console.print(f"[green]Report exported:[/green] {rep['html']} | {rep['pdf']} | {rep['sarif']} | {rep['json']}")


@app.command("benchmark-bandit")
def cmd_benchmark_bandit(
    config: Path = typer.Option(Path("configs/tabular_adult.yaml"), "--config", "-c", help="Experiment YAML config."),
    seed: int = typer.Option(42, "--seed", help="Random seed."),
    budget: int = typer.Option(20000, "--budget", help="Query budget per method (one pull costs up to about 3,200 queries)."),
    out: Path = typer.Option(Path("outputs/bandit_benchmark.json"), "--out", help="JSON path to save benchmark."),
) -> None:
    """Compare UCB1 bandit vs fixed round-robin suite (queries to 95% of worst severity)."""
    from arena.core.config import detect_device, set_global_seed
    from arena.data import load_dataset
    from arena.models import train_model
    from arena.search import (
        UCBBanditSearch,
        default_arms_for_modality,
        queries_to_reach_fraction,
        run_round_robin_baseline,
    )

    _print_banner()
    cfg = load_config(config, mode_override="fast")
    set_global_seed(seed)
    ds = load_dataset(cfg.data, seed=seed)
    target = train_model(ds, cfg.model, seed=seed, device=detect_device(cfg.device))
    arms = default_arms_for_modality(ds.modality.value)

    target.reset_queries()
    ucb_out = UCBBanditSearch(arms=arms, query_budget=budget, seed=seed).run(target, ds)
    target.reset_queries()
    rr_out = run_round_robin_baseline(target, ds, arms=arms, query_budget=budget, seed=seed)

    worst = max(ucb_out["best_severity"], rr_out["best_severity"], 0.1)
    thresh = 0.95 * worst
    q_ucb = queries_to_reach_fraction(ucb_out["history"], thresh)
    q_rr = queries_to_reach_fraction(rr_out["history"], thresh)
    payload = {
        "dataset": ds.name,
        "model": cfg.model.name,
        "seed": seed,
        "budget": budget,
        "target_95pct_severity": round(thresh, 3),
        "ucb_best_severity": ucb_out["best_severity"],
        "rr_best_severity": rr_out["best_severity"],
        "ucb_queries_to_95pct": q_ucb,
        "rr_queries_to_95pct": q_rr,
        "ucb_best_arm": ucb_out["best_arm"],
        "rr_best_arm": rr_out["best_arm"],
        "ucb_history": ucb_out["history"],
        "rr_history": rr_out["history"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    console.print_json(json.dumps({k: v for k, v in payload.items() if not k.endswith("_history")}, indent=2))


@app.command("dashboard")
def cmd_dashboard() -> None:
    """Launch the interactive Streamlit live dashboard."""
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    console.print(f"[cyan]Launching Streamlit dashboard:[/cyan] {app_path}")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


@app.command("reproduce")
def cmd_reproduce(
    paper: bool = typer.Option(True, "--paper", help="Run the cross-modality experiment matrix & analysis notebook."),
    fast: bool = typer.Option(True, "--fast/--full", help="Fast CPU settings (default) or full paper protocol."),
    out_dir: Path = typer.Option(Path("outputs/paper_v2"), "--out", help="Output directory."),
    seeds: list[int] = typer.Option([0, 1, 2, 3, 4], "--seed", help="Run seeds (repeat the flag)."),
    only: list[str] = typer.Option([], "--only", help="Filter: modality=image, dataset=adult, model=mlp, or a bare dataset name (repeatable; same key OR-ed, different keys AND-ed)."),
    resume: bool = typer.Option(False, "--resume", help="Skip units already finished in --out (an interrupt loses at most one unit)."),
    export_only: bool = typer.Option(False, "--export-only", help="Only rebuild tables/figures/hypotheses from all units in --out."),
    blocks: list[str] = typer.Option([], "--blocks", help="Compute only these blocks, e.g. --blocks fidelity --blocks constraints; then use --export-only."),
    adaptive_seeds: bool = typer.Option(True, "--adaptive-seeds/--no-adaptive-seeds",
                                        help="F2: add seeds for INCONCLUSIVE H2-H5 (off for the laptop fast run)."),
) -> None:
    """Reproduce the paper: real-data baselines, threat matrix, H1-H6 with hierarchical-bootstrap CIs.

    Uses REAL datasets only (downloaded once to data_cache/); an unavailable dataset is listed under
    "skipped" in hypotheses.json, never replaced by synthetic data. Writes results_summary.csv/.tex,
    findings.csv, runs.csv, bandit_benchmark.csv, hypotheses.json and arena_analysis.ipynb.
    """
    _print_banner()
    from arena.core.config import detect_device
    from arena.experiments import export_only as _export_only
    from arena.experiments import run_paper

    if export_only:
        _export_only(out_dir, mode="fast" if fast else "full")
        return

    run_paper(mode="fast" if fast else "full", out_dir=out_dir, seeds=list(seeds), only=list(only) or None,
              resume=resume, device=detect_device("auto"), adaptive_seeds=adaptive_seeds, blocks=list(blocks) or None)


@app.command("ablate")
def cmd_ablate(
    name: str = typer.Argument(..., help="eps_dimension | selfplay_rounds | at_method | batch_size | severity_weights"),
    out_dir: Path = typer.Option(Path("outputs/paper_v2/ablations"), "--out", help="Output directory."),
    config_dir: Path = typer.Option(Path("configs/ablations"), "--configs", help="Directory of <name>.yaml configs."),
) -> None:
    """Run one Phase H ablation from configs/ablations/<name>.yaml; writes <out>/<name>.csv and .tex.

    eps_dimension, batch_size and severity_weights reuse the stored results of the config's source_run
    (run `arena reproduce --paper` first); selfplay_rounds and at_method train models.
    """
    _print_banner()
    from arena.ablations import run_ablation

    df = run_ablation(name, out_dir=out_dir, config_dir=config_dir)
    console.print(df.to_string(index=False))


@app.command("paper-assets")
def cmd_paper_assets(
    run: Path = typer.Option(Path("outputs/paper_v2/fast"), "--run", help="Run directory written by `arena reproduce`."),
    out_dir: Path = typer.Option(Path("outputs/paper_v2"), "--out", help="Where figures/, tables/ and paper_run.tex go."),
    fast: bool = typer.Option(True, "--fast/--full", help="Which protocol the run used (named in the paper)."),
    skip_arena_runs: bool = typer.Option(False, "--skip-arena-runs", help="Skip the Pareto/self-play runs (they train models)."),
    full_run: Path | None = typer.Option(None, "--full-run", help="Full-size run of the scan and constraint blocks to report beside --run."),
) -> None:
    """Build every paper figure (PDF+PNG) and table (LaTeX+CSV) from stored results; nothing typed by hand."""
    _print_banner()
    from arena.paper_assets import build

    build(run, out_dir, mode="fast" if fast else "full", with_arena_runs=not skip_arena_runs, full=full_run)
    console.print(f"assets written to {out_dir}/figures and {out_dir}/tables")


@app.command("show-results")
def cmd_show_results(
    db: Path = typer.Option(Path("outputs/arena_results.db"), "--db", help="SQLite results database path."),
    table: str = typer.Option("runs", "--table", help="Table: runs | attack_results | defence_results | selfplay_rounds."),
    limit: int = typer.Option(20, "--limit", help="Maximum rows to print."),
) -> None:
    """Inspect stored ARENA results."""
    from arena.core.results_store import ResultsStore

    tables = ("runs", "attack_results", "defence_results", "selfplay_rounds")
    if table not in tables:
        raise _usage_error(f"Unknown table '{table}'. Use one of: {', '.join(tables)}.")
    if not db.is_file():
        raise _usage_error(f"No results database at {db}. Run `arena train` or `arena attack` first.")
    store = ResultsStore(db, db.parent / "parquet")
    df = store.read_table(table)
    if df.empty:
        console.print(f"[yellow]No rows in table '{table}'.[/yellow]")
        return
    cols = [c for c in df.columns if not c.endswith("_json")][:10]
    console.print(df[cols].tail(limit).to_string(index=False))


@app.command("info")
def cmd_info() -> None:
    """Show detected device and key library versions."""
    from arena.core.config import collect_library_versions, detect_device

    payload = {"device": detect_device(), "versions": collect_library_versions()}
    console.print_json(json.dumps(payload, indent=2))


@app.command("version")
def cmd_version() -> None:
    """Print version, responsible-use notice, and design decisions."""
    _print_banner()
    console.print(DECISIONS)


if __name__ == "__main__":
    app()
