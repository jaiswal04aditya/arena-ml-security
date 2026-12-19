"""PDF report export using WeasyPrint when available, with ReportLab pure-Python fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_pdf(
    html_path: str | Path,
    pdf_path: str | Path,
    context: dict[str, Any],
) -> tuple[Path, str]:
    """Render PDF report; returns `(path, engine_used)`."""
    out = Path(pdf_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Prefer WeasyPrint when system native GTK/Pango libraries work
    try:
        import weasyprint

        weasyprint.HTML(filename=str(html_path)).write_pdf(str(out))
        return out, "weasyprint"
    except Exception:
        pass

    # Pure-Python cross-platform fallback via ReportLab
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc = SimpleDocTemplate(str(out), pagesize=letter, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story: list[Any] = []

    story.append(Paragraph("ARENA Security Evaluation Report", styles["Title"]))
    meta_line = (
        f"Model: <b>{context.get('model_name')}</b> | Dataset: <b>{context.get('dataset_name')}</b> | "
        f"Modality: <b>{context.get('modality')}</b> | Config Hash: <b>{context.get('config_hash')}</b>"
    )
    story.append(Paragraph(meta_line, styles["Normal"]))
    story.append(
        Paragraph(
            f"Summary: Max Severity <b>{context.get('max_severity', 0):.2f}</b> "
            f"({str(context.get('max_band', 'none')).upper()}) | "
            f"Clean Metric ({context.get('primary_metric', 'accuracy')}): "
            f"<b>{context.get('clean_metric', 0):.4f}</b>",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 12))

    # Plot image if available
    sev_plot = context.get("severity_plot_path")
    if sev_plot and Path(sev_plot).exists():
        story.append(Image(str(sev_plot), width=480, height=220))
        story.append(Spacer(1, 12))

    # Findings table
    story.append(Paragraph("Findings (with ML-Severity Components & OWASP Tags)", styles["Heading2"]))
    rows = [["Attack", "Family", "Eps", "Clean", "Robust", "I / E (K,C,V)", "Score", "Band", "OWASP"]]
    for f in context.get("findings", [])[:25]:
        if f.get("status") == "ok":
            comp = (
                f"{f.get('impact', 0):.2f}/{f.get('exploitability', 0):.2f} "
                f"({f.get('k_score', 0):.1f},{f.get('c_score', 0):.1f},{f.get('v_score', 0):.1f})"
            )
            rows.append(
                [
                    str(f.get("attack_name", "")),
                    str(f.get("family", "")),
                    f"{float(f.get('epsilon') or 0):.2f}",
                    f"{float(f.get('clean_metric') or 0):.3f}",
                    f"{float(f.get('robust_metric') or 0):.3f}",
                    comp,
                    f"{float(f.get('severity_score') or 0):.2f}",
                    str(f.get("severity_band", "")).upper(),
                    str(f.get("owasp_id", ""))[:18],
                ]
            )
        else:
            rows.append(
                [
                    str(f.get("attack_name", "")),
                    str(f.get("family", "")),
                    "-",
                    "-",
                    "-",
                    str(f.get("reason", "N/A"))[:22],
                    "0.00",
                    "N/A",
                    str(f.get("owasp_id", ""))[:18],
                ]
            )

    tbl = Table(rows, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 12))

    sens = context.get("sensitivity", {})
    if sens:
        story.append(Paragraph("Severity Weight Sensitivity Analysis", styles["Heading2"]))
        story.append(
            Paragraph(
                f"Base weight I={sens.get('base_impact_weight')}, delta=+/-{sens.get('delta')}: "
                f"Kendall tau (+) = <b>{sens.get('kendall_tau_plus')}</b>, "
                f"Kendall tau (-) = <b>{sens.get('kendall_tau_minus')}</b>.",
                styles["Normal"],
            )
        )

    doc.build(story)
    return out, "reportlab"
