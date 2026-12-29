"""Severity badge (SVG) and short Markdown summary written next to every scan report."""

from __future__ import annotations

from typing import Any

BAND_COLORS = {"none": "#64748b", "low": "#16a34a", "medium": "#d97706", "high": "#dc2626", "critical": "#7f1d1d"}


def severity_badge(score: float, band: str, n_run: int) -> str:
    """The badge states the measured severity, never "secure": a cheap scan cannot show that."""
    label, value = "ML severity", f"{score:.1f} {band}" if n_run else "no result"
    color = BAND_COLORS.get(band, "#64748b") if n_run else "#64748b"
    w1, w2 = 7 * len(label) + 12, 7 * len(value) + 14
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w1 + w2}" height="20" role="img" aria-label="{label}: {value}">'
            f'<title>{label}: {value}</title><clipPath id="r"><rect width="{w1 + w2}" height="20" rx="3"/></clipPath>'
            f'<g clip-path="url(#r)"><rect width="{w1}" height="20" fill="#334155"/>'
            f'<rect x="{w1}" width="{w2}" height="20" fill="{color}"/></g>'
            f'<g fill="#fff" text-anchor="middle" font-family="Verdana,DejaVu Sans,sans-serif" font-size="11">'
            f'<text x="{w1 / 2}" y="14">{label}</text><text x="{w1 + w2 / 2}" y="14">{value}</text></g></svg>\n')


def scan_markdown(res: dict[str, Any], model_name: str) -> str:
    """Summary for a pull request or `$GITHUB_STEP_SUMMARY`."""
    lines = [f"### ARENA scan of `{model_name}`: {'PASS' if res['passed'] else 'FAIL'}", "",
             f"Max severity **{res['max_severity']:.2f} / 10** ({res['max_band']}), gate `{res['fail_on']}`, "
             f"clean metric {res['clean_metric']:.4f}.", "",
             "| Attack | Strength | Success rate | Severity | Band |", "|---|---|---|---|---|"]
    for f in res["findings"]:
        if f["status"] == "ok":
            lines.append(f"| {f['attack_name']} | {f['epsilon']:g} | {f['attack_success_rate']:.1%} | {f['severity_score']:.2f} | {f['severity_band']} |")
        else:
            lines.append(f"| {f['attack_name']} | – | not applicable | – | – |")
    lines += ["", *[f"- {w}" for w in res["warnings"]], "", "A passing scan is not proof of safety.", ""]
    return "\n".join(lines)
