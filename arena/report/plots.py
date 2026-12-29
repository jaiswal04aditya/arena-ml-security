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


def plot_robustness_curves(curves: dict[str, list[dict[str, float]]], out_path: str | Path) -> Path:
    """Share of initially correct rows still correct at each attack strength, one line per model."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, pts in curves.items():
        ax.plot([p["epsilon"] for p in pts], [p["still_correct"] for p in pts], marker="o", linewidth=2, label=name)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Attack strength (standard deviations per feature)")
    ax.set_ylabel("Rows still correct")
    ax.grid(alpha=0.25)
    if len(curves) > 1:
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return Path(out_path)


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


# ---- Paper figures (Phase C/J): one style, colour-blind-safe palette, PDF + PNG -------------------
# Okabe-Ito qualitative palette (colour-blind safe) and cividis for continuous scales.
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def paper_style() -> None:
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 150, "savefig.bbox": "tight",
                         "axes.prop_cycle": plt.cycler(color=OKABE_ITO), "pdf.fonttype": 42})


def save_figure(fig: Any, out_stem: str | Path) -> list[Path]:
    """Write `<stem>.pdf` and `<stem>.png`; returns both paths."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    for p in paths:
        fig.savefig(p, dpi=200 if p.suffix == ".png" else None, metadata={"CreationDate": None} if p.suffix == ".pdf" else None)
    plt.close(fig)
    return paths


def plot_family_heatmap(wide: Any, out_stem: str | Path) -> list[Path]:
    """Threat family x model heatmap of worst-case severity, one panel per modality."""
    paper_style()
    scopes = [c for c in ("evasion", "corruption", "shift", "poisoning", "test_time") if c in wide.columns]
    mods = [m for m in ("image", "tabular", "text") if m in set(wide["modality"])]
    heights = [max(1, (wide.modality == m).sum()) for m in mods]
    fig, axes = plt.subplots(len(mods), 1, figsize=(4.2, 0.32 * sum(heights) + 0.9 * len(mods)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    im = None
    for ax, m in zip(axes[:, 0], mods):
        sub = wide[wide.modality == m]
        vals = sub[scopes].to_numpy(dtype=float)
        im = ax.imshow(np.ma.masked_invalid(vals), cmap="cividis", vmin=0, vmax=10, aspect="auto")
        ax.set_yticks(range(len(sub)), [f"{d}/{mo}".replace("zoo:", "") for d, mo in zip(sub.dataset, sub.model)])
        ax.set_xticks(range(len(scopes)), [s.replace("_", "-") for s in scopes])
        ax.set_title(m, loc="left")
        for (i, j), v in np.ndenumerate(vals):
            ax.text(j, i, "n/a" if not np.isfinite(v) else f"{v:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if np.isfinite(v) and v < 6 else "black")
    if im is not None:
        fig.colorbar(im, ax=axes[:, 0].tolist(), shrink=0.8, label="worst ML-Severity (0-10)")
    return save_figure(fig, out_stem)


def plot_anytime_curves(curves: list[dict[str, Any]], grid: Any, out_stem: str | Path) -> list[Path]:
    """Mean fraction of the worst case found vs fraction of the query budget, per strategy and modality."""
    paper_style()
    mods = [m for m in ("image", "tabular", "text") if any(c["modality"] == m for c in curves)]
    fig, axes = plt.subplots(1, len(mods), figsize=(2.4 * len(mods), 2.2), squeeze=False, sharey=True)
    names = sorted({c["strategy"] for c in curves})
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
    for ax, m in zip(axes[0], mods):
        for k, name in enumerate(names):
            cs = [c["curve"] for c in curves if c["modality"] == m and c["strategy"] == name]
            if cs:
                ax.plot(grid, np.mean(cs, axis=0), linestyle=styles[k % len(styles)], label=name.replace("_", " "),
                        color=OKABE_ITO[k % len(OKABE_ITO)], linewidth=1.1)
        ax.axhline(0.95, color="grey", linewidth=0.6, linestyle=":")
        ax.set_title(m, loc="left")
        ax.set_xlabel("fraction of query budget")
        ax.set_ylim(0, 1.02)
    axes[0][0].set_ylabel("worst case found (fraction)")
    axes[0][-1].legend(loc="lower right", frameon=False)
    return save_figure(fig, out_stem)


def plot_fidelity(summary: Any, out_stem: str | Path) -> list[Path]:
    """Kendall tau between scan and reference vs scan budget (log x), 95% bootstrap CI over models."""
    paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    k = 0
    for (scope, strat), g in summary.groupby(["scope", "strategy"]):
        if scope != "all" and strat != summary.strategy.iloc[0]:
            continue
        g = g[np.isfinite(g.kendall_tau)].sort_values("budget_frac")
        if g.empty:  # tau undefined (fewer than 3 models or constant severities): nothing to draw
            continue
        x = g.budget_frac.to_numpy() * (1 + 0.04 * k)
        y = g.kendall_tau.to_numpy()
        err = np.vstack([y - g.tau_ci_low.to_numpy(), g.tau_ci_high.to_numpy() - y])
        ax.errorbar(x, y, yerr=np.clip(err, 0, None), marker="os^dv<>"[k % 7], capsize=2, linewidth=1,
                    color=OKABE_ITO[k % len(OKABE_ITO)], label=f"{scope}, {strat.replace('_', ' ')}")
        k += 1
    ax.axhline(0.7, color="grey", linestyle=":", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(0.007, 1.6)
    if k == 0:
        ax.text(0.03, 0.5, "tau undefined (too few models)", fontsize=7)
    ax.set_xlabel("scan budget (fraction of reference queries)")
    ax.set_ylabel("Kendall tau vs reference")
    ax.set_ylim(-1.05, 1.05)  # tau's full range: a cropped axis hid negative values
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    return save_figure(fig, out_stem)
