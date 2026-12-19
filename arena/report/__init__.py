"""Report generation exports (JSON, SARIF, HTML, PDF, plots)."""

from arena.report.generator import generate_full_report
from arena.report.sarif import build_sarif, write_sarif

__all__ = ["build_sarif", "generate_full_report", "write_sarif"]
