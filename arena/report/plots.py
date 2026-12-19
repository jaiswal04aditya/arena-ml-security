"""Static matplotlib plot generators for reports, Pareto fronts, and self-play."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BAND_COLORS = {
    "none": "#94a3b8",
    "low": "#22c55e",
    "medium": "#f59e0b",
    "high": "#ef4444",
    "critical": "#7f1d1d",
}


def plot_severity_bars(findings: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Horizontal bar chart of ML-Severity scores with band colors."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    active = [f for f in findings if f.get("status") == "ok"]
    fig, ax = plt.subplots(figsize=(8.5, max(3.2, 0.42 * len(active) + 1.2)))
    if not active:
        ax.text(0.5, 0.5, "No applicable findings", ha="center", va="center")
        ax.set_axis_off()
    else:
        active = sorted(active, key=lambda r: float(r.get("severity_score", 0.0)))
        labels = [
            f"{r['attack_name']} (e={r.get('epsilon')})" for r in active
        ]
        scores = [float(r.get("severity_score", 0.0)) for r in active]
        colors = [BAND_COLORS.get(str(r.get("severity_band", "low")), "#64748b") for r in active]
        bars = ax.barh(labels, scores, color=colors, edgecolor="#1e293b", linewidth=0.5)
        ax.set_xlim(0, 10.6)
        ax.set_xlabel("ML-Severity Score (0-10)")
        ax.set_title("ARENA Threat Severity Profile")
        ax.axvline(4.0, color="#f59e0b", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axvline(7.0, color="#ef4444", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.axvline(9.0, color="#7f1d1d", linestyle="--", linewidth=0.8, alpha=0.6)
        for bar, s in zip(bars, scores):
            ax.text(s + 0.12, bar.get_y() + bar.get_height() / 2, f"{s:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_pareto_front(defence_rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Scatter plot of Clean Accuracy vs Robust Accuracy highlighting Pareto front."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    if not defence_rows:
        ax.text(0.5, 0.5, "No defence evaluations", ha="center", va="center")
        ax.set_axis_off()
    else:
        ca = np.array([float(r["clean_accuracy"]) for r in defence_rows])
        ra = np.array([float(r["robust_accuracy"]) for r in defence_rows])
        lat = np.array([max(0.05, float(r.get("latency_ms", 0.5))) for r in defence_rows])
        pareto = np.array([bool(r.get("is_pareto", False)) for r in defence_rows])
        sizes = 60 + 220 * (lat / max(float(np.max(lat)), 1e-6))

        if np.any(~pareto):
            ax.scatter(ca[~pareto], ra[~pareto], s=sizes[~pareto], c="#94a3b8", alpha=0.65, label="Dominated")
        if np.any(pareto):
            ax.scatter(ca[pareto], ra[pareto], s=sizes[pareto], c="#0ea5e9", edgecolor="#0f172a", linewidth=1.2, label="Pareto front")
            p_idx = np.where(pareto)[0]
            order = p_idx[np.argsort(ca[p_idx])]
            ax.plot(ca[order], ra[order], color="#0284c7", linestyle="--", linewidth=1.2)
        for r in defence_rows:
            ax.annotate(
                str(r["defence_combo"]),
                (float(r["clean_accuracy"]), float(r["robust_accuracy"])),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7.2,
            )
        ax.set_xlabel("Clean Metric (Accuracy / Macro-F1)")
        ax.set_ylabel("Robust Metric (under attack)")
        ax.set_title("Defence Pareto Front (marker size ~ inference latency)")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_selfplay_rounds(rounds: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Line chart showing severity across self-play rounds (standard vs adaptive)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    if not rounds:
        ax.text(0.5, 0.5, "No self-play rounds", ha="center", va="center")
        ax.set_axis_off()
    else:
        xs = [int(r["round_num"]) for r in rounds]
        ys = [float(r["severity_score"]) for r in rounds]
        labels = [f"R{r['round_num']}\n{r['defence_name']}" for r in rounds]
        colors = ["#ef4444" if r.get("adaptive") else "#2563eb" for r in rounds]
        ax.plot(xs, ys, color="#334155", linewidth=1.5, zorder=1)
        ax.scatter(xs, ys, c=colors, s=110, edgecolor="#0f172a", zorder=2)
        for x, y, lbl in zip(xs, ys, labels):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 10.5)
        ax.set_ylabel("ML-Severity Score (0-10)")
        ax.set_title("Self-Play Arena: Severity Across Rounds (Red = Adaptive)")
        ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
