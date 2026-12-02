"""Report integrity checks (B10-T1/T2, P7-4).

T2: the report must pass the structural schema (`validate_report`).
T1: every numeral in the rendered text must equal a value present in the
report, with backticked spans treated as opaque identifiers (lesion ids,
hashes, engine version, reason codes).

The check is deliberately strict on formatting: the renderer prints values
with `str()` and this module compares numeral strings to `str()` of report
numbers, so a rounded or altered numeral is foreign by construction.
"""

from __future__ import annotations

import re

from report.structured import validate_report

# Token boundaries exclude word characters so digits inside identifiers
# (sha256, T0, cc_0001 when not backticked) are not mistaken for values.
_NUMERAL = re.compile(
    r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?(?![A-Za-z0-9_.])"
)
_BACKTICK_SPAN = re.compile(r"`[^`]*`")


class ReportIntegrityError(ValueError):
    """Rendered text contains a numeral the report cannot source."""


def numeric_values(report: dict) -> set[str]:
    """Every number in the report, formatted exactly as the renderer prints."""
    values: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, bool):
            return
        elif isinstance(node, (int, float)):
            values.add(str(node))

    walk(report)
    return values


def numeral_tokens(rendered: str) -> list[str]:
    """Numeric tokens outside backticked spans."""
    return _NUMERAL.findall(_BACKTICK_SPAN.sub("", rendered))


def foreign_numerals(report: dict, rendered: str) -> list[str]:
    allowed = numeric_values(report)
    return [token for token in numeral_tokens(rendered) if token not in allowed]


def check_report_integrity(report: dict, rendered: str) -> None:
    """Raise if the report is structurally invalid or the text adds numerals."""
    validate_report(report)
    offenders = foreign_numerals(report, rendered)
    if offenders:
        raise ReportIntegrityError(
            f"numerals not present in the report: {sorted(set(offenders))}"
        )
