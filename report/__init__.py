"""Structured report: engine-sourced numbers only (B10)."""

from report.integrity import (
    ReportIntegrityError,
    check_report_integrity,
    foreign_numerals,
)
from report.render import render_markdown
from report.structured import (
    CATEGORIES,
    NOT_EVALUABLE,
    SCHEMA,
    ReportError,
    TimepointInput,
    build_report,
    validate_report,
)

__all__ = [
    "CATEGORIES",
    "NOT_EVALUABLE",
    "SCHEMA",
    "ReportError",
    "ReportIntegrityError",
    "TimepointInput",
    "build_report",
    "check_report_integrity",
    "foreign_numerals",
    "render_markdown",
    "validate_report",
]
