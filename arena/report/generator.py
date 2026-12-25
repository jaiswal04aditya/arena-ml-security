"""Unified report generator writing JSON, SARIF, HTML, PDF, and PNG plots."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from arena.report.pdf import render_pdf
from arena.report.plots import plot_pareto_front, plot_selfplay_rounds, plot_severity_bars
from arena.report.sarif import build_sarif, write_sarif
from arena.scoring.sensitivity import severity_sensitivity_analysis
from arena.scoring.severity import SeverityScore, severity_by_family

TEMPLATE_DIR = Path(__file__).parent / "templates"


def generate_full_report(
    *,
    out_dir: str | Path,
    model_name: str,
    dataset_name: str,
    modality: str,
    primary_metric: str,
    clean_metric: float,
    config_hash: str,
    findings: list[dict[str, Any]],
    library_versions: dict[str, str] | None = None,
    defence_rows: list[dict[str, Any]] | None = None,
    selfplay_rows: list[dict[str, Any]] | None = None,
    impact_weight: float = 0.7,
    sensitivity_delta: float = 0.1,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Generate JSON, SARIF, HTML, and PDF security reports with zero manual editing."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    active = [f for f in findings if f.get("status") == "ok"]
    max_sev = max((float(f.get("severity_score", 0.0)) for f in active), default=0.0)
    top_finding = max(active, key=lambda f: float(f.get("severity_score", 0.0)), default=None)
    max_band = str(top_finding.get("severity_band", "none")) if top_finding else "none"

    sev_objs = [
        SeverityScore(
            score=float(f.get("severity_score", 0.0)),
            band=str(f.get("severity_band", "none")),
            impact=float(f.get("impact", 0.0)),
            exploitability=float(f.get("exploitability", 0.0)),
            k_score=float(f.get("k_score", 0.5)),
            c_score=float(f.get("c_score", 0.5)),
            v_score=float(f.get("v_score", 0.5)),
            impact_weight=impact_weight,
            exploitability_weight=round(1.0 - impact_weight, 4),
            owasp_id=str(f.get("owasp_id", "")),
        )
        for f in active
    ]
    labels = [f"{f['attack_name']}(e={f.get('epsilon')})" for f in active]
    sensitivity = severity_sensitivity_analysis(
        sev_objs, labels=labels, base_impact_weight=impact_weight, delta=sensitivity_delta
    )

    sev_plot = plot_severity_bars(findings, target_dir / "severity.png")
    pareto_plot = plot_pareto_front(defence_rows, target_dir / "pareto.png") if defence_rows else None
    sp_plot = plot_selfplay_rounds(selfplay_rows, target_dir / "selfplay.png") if selfplay_rows else None

    context: dict[str, Any] = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "modality": modality,
        "primary_metric": primary_metric,
        "clean_metric": float(clean_metric),
        "config_hash": config_hash,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "max_severity": max_sev,
        "max_band": max_band,
        "severity_by_family": severity_by_family(findings),
        "n_applicable": len(active),
        "findings": findings,
        "sensitivity": sensitivity,
        "defence_rows": defence_rows or [],
        "selfplay_rows": selfplay_rows or [],
        "library_versions": library_versions or {},
        "warnings": warnings or [],
        "severity_plot_path": str(sev_plot),
        "severity_plot_uri": sev_plot.name,
        "pareto_plot_uri": pareto_plot.name if pareto_plot else "",
        "selfplay_plot_uri": sp_plot.name if sp_plot else "",
    }

    # 1. JSON
    json_path = target_dir / "report.json"
    json_path.write_text(json.dumps(context, indent=2, default=str), encoding="utf-8")

    # 2. SARIF
    sarif_doc = build_sarif(findings, model_name=model_name, dataset_name=dataset_name, config_hash=config_hash,
                            severity_by_family=context["severity_by_family"])
    sarif_path = write_sarif(sarif_doc, target_dir / "report.sarif")

    # 3. HTML
    env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=select_autoescape(["html"]))
    html_text = env.get_template("report.html").render(**context)
    html_path = target_dir / "report.html"
    html_path.write_text(html_text, encoding="utf-8")

    # 4. PDF
    pdf_path, pdf_engine = render_pdf(html_path, target_dir / "report.pdf", context)

    return {
        "json": str(json_path),
        "sarif": str(sarif_path),
        "html": str(html_path),
        "pdf": str(pdf_path),
        "pdf_engine": pdf_engine,
        "severity_plot": str(sev_plot),
        "max_severity": max_sev,
        "max_band": max_band,
        "sensitivity": sensitivity,
    }
