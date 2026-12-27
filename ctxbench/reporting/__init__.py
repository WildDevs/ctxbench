"""Reporting: result store, Markdown report, charts and comparison mode."""

from .charts import generate_charts
from .compare import build_comparison, load_results
from .report import render_full, render_markdown, render_short, write_report
from .store import ResultStore, SCHEMA_VERSION

__all__ = [
    "generate_charts",
    "build_comparison",
    "load_results",
    "render_full",
    "render_markdown",
    "render_short",
    "write_report",
    "ResultStore",
    "SCHEMA_VERSION",
]
