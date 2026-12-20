"""SARIF 2.1.0 report generator for GitHub Code Scanning integration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from arena import __version__


def _band_to_sarif_level(band: str) -> str:
    b = band.lower()
    if b in ("critical", "high"):
        return "error"
    if b == "medium":
        return "warning"
    return "note"


def build_sarif(
    findings: list[dict[str, Any]],
    model_name: str = "model",
    dataset_name: str = "dataset",
    config_hash: str = "",
    severity_by_family: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert ARENA findings into a valid SARIF 2.1.0 JSON document.

    Per-family worst severity (Phase C1) goes in the run's property bag, as SARIF allows.
    """
    rules_map: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for f in findings:
        if f.get("status") != "ok":
            continue
        attack = str(f.get("attack_name", "unknown"))
        rule_id = f"ARENA/{f.get('family', 'threat')}/{attack}"
        owasp = str(f.get("owasp_id", ""))
        score = float(f.get("severity_score", 0.0))
        band = str(f.get("severity_band", "low"))

        if rule_id not in rules_map:
            rules_map[rule_id] = {
                "id": rule_id,
                "name": f"{attack}_{f.get('family', '')}",
                "shortDescription": {"text": f"ML security threat: {attack} ({owasp})"},
                "fullDescription": {
                    "text": (
                        f"Evaluates classifier robustness against {attack} "
                        f"mapped to {owasp}."
                    )
                },
                "defaultConfiguration": {"level": _band_to_sarif_level(band)},
                "properties": {
                    "tags": ["ml-security", str(f.get("family", "")), owasp],
                    "security-severity": f"{score:.1f}",
                },
            }

        results.append(
            {
                "ruleId": rule_id,
                "level": _band_to_sarif_level(band),
                "message": {
                    "text": (
                        f"[{band.upper()} {score:.2f}/10] {attack} (eps={f.get('epsilon')}) on "
                        f"{model_name}/{dataset_name}: clean={f.get('clean_metric', 0):.3f}, "
                        f"robust={f.get('robust_metric', 0):.3f}, "
                        f"I={f.get('impact', 0):.3f}, E={f.get('exploitability', 0):.3f} "
                        f"(K={f.get('k_score', 0):.2f}, C={f.get('c_score', 0):.2f}, V={f.get('v_score', 0):.2f}) "
                        f"| {owasp}"
                    )
                },
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": f"models/{model_name}"},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "config_hash": config_hash,
                    "severity_score": score,
                    "severity_band": band,
                    "owasp_id": owasp,
                    "impact": f.get("impact"),
                    "exploitability": f.get("exploitability"),
                    "k_score": f.get("k_score"),
                    "c_score": f.get("c_score"),
                    "v_score": f.get("v_score"),
                },
            }
        )

    return {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ARENA",
                        "version": __version__,
                        "informationUri": "https://example.org/arena-ml-security",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
                "properties": {"severityByFamily": severity_by_family or {}, "configHash": config_hash},
            }
        ],
    }


def write_sarif(sarif_doc: dict[str, Any], out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sarif_doc, indent=2), encoding="utf-8")
    return path
