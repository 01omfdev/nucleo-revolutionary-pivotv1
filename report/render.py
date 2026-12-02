"""Markdown renderer for the structured report (B10 / P7-2).

Reads only `nucleo.report/1`. Values are printed verbatim with `str()` (the
shortest round-trip form), so the number on the page is exactly the number
in the report: no rounding, no arithmetic, no free text containing
quantities. Identifiers (lesion ids, mask hashes, engine version, reason
codes) are backticked so the P7-4 numeral audit can separate them from
quantities. The output is deterministic: no timestamps, no locale.
"""

from __future__ import annotations

from report.structured import validate_report


def _number(value) -> str:
    return str(value)


def _targets(targets: list[str]) -> str:
    return ", ".join(f"`{target}`" for target in targets) if targets else "none"


def render_markdown(report: dict) -> str:
    validate_report(report)
    counts = report["counts"]
    lines = [
        "# Structured oncology report",
        "",
        f"Schema: `{report['schema']}` | Engine: `{report['engine_version']}`",
        "",
        f"Timepoints: {_number(counts['n_timepoints'])} | "
        f"Targets: {_number(counts['n_targets'])}",
    ]

    for timepoint in report["timepoints"]:
        lines += ["", f"## `{timepoint['label']}` - {timepoint['category']}", ""]
        if timepoint["spacing_mm"] is not None:
            sz, sy, sx = timepoint["spacing_mm"]
            lines.append(
                f"Spacing: {_number(sz)} x {_number(sy)} x {_number(sx)} mm"
            )
        if timepoint["mask_sha256"] is not None:
            lines.append(f"Mask sha256: `{timepoint['mask_sha256']}`")
        if timepoint["sum_mm"] is None:
            lines.append("Sum of diameters: not evaluable")
        else:
            lines.append(f"Sum of diameters: {_number(timepoint['sum_mm'])} mm")
        lines.append(
            "Confirmation required: "
            + ("yes" if timepoint["needs_confirmation"] else "no")
        )
        lines.append(f"Targets: {_targets(timepoint['targets'])}")
        lines.append(f"Reason: `{timepoint['reason']}`")

        lines.append("")
        if timepoint["lesions"]:
            lines.append(
                "| Lesion | Organ | Kind | Diameter (mm) | Rule | Volume (mL) "
                "| Voxels | Slice | Z range | Measurable |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for row in timepoint["lesions"]:
                z_min, z_max = row["z_range"]
                lines.append(
                    f"| `{row['lesion_id']}` | {row['organ']} | {row['kind']} "
                    f"| {_number(row['diameter_mm'])} | {row['diameter_rule']} "
                    f"| {_number(row['volume_ml'])} | {_number(row['voxel_count'])} "
                    f"| {_number(row['axial_slice_z'])} | {z_min} to {z_max} "
                    f"| {'yes' if row['measurable'] else 'no'} |"
                )
        else:
            lines.append("_No lesions detected._")

    return "\n".join(lines) + "\n"
