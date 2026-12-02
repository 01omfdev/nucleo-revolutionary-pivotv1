"""Structured oncology report (B10 / P7-1).

Every number in the report originates in an engine object:
`ComponentMeasurement`, `engine.recist.as_recist_lesion`, `is_measurable`,
`select_targets`, `sod`, `evaluate`. The builder does no clinical
arithmetic of its own, carries no timestamps and no patient identifiers,
and is byte-deterministic for identical inputs.

`validate_report` is the structural contract the B10 tests enforce
(P7-4 adds the numeral audit: every numeral the renderer prints must equal
a value present in this report).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from engine import __version__ as ENGINE_VERSION
from engine.measure import ComponentMeasurement, as_recist_lesion
from engine.recist import (
    BASELINE,
    CR,
    NODAL,
    NON_NODAL,
    PD,
    PR,
    SD,
    Timepoint,
    evaluate,
    is_measurable,
    select_targets,
)

SCHEMA = "nucleo.report/1"
NOT_EVALUABLE = "NOT_EVALUABLE"
CATEGORIES = (BASELINE, CR, PR, SD, PD, NOT_EVALUABLE)
DIAMETER_RULES = {NON_NODAL: "axial_diameter_mm", NODAL: "axial_short_axis_mm"}


class ReportError(ValueError):
    """A report that does not satisfy the schema contract."""


@dataclass(frozen=True)
class TimepointInput:
    label: str
    measurements: tuple[ComponentMeasurement, ...]
    mask_sha256: str | None = None
    spacing_mm: tuple[float, float, float] | None = None


def _lesion_row(measurement: ComponentMeasurement, organ: str, kind: str) -> dict:
    lesion = as_recist_lesion(measurement, organ, kind)
    return {
        "lesion_id": measurement.lesion_id,
        "organ": organ,
        "kind": kind,
        "diameter_mm": lesion.diameter_mm,
        "diameter_rule": DIAMETER_RULES[kind],
        "volume_ml": measurement.volume_ml,
        "voxel_count": measurement.voxel_count,
        "centroid_mm": list(measurement.centroid_mm),
        "z_range": list(measurement.z_range),
        "axial_slice_z": measurement.axial_slice_z,
        "measurable": is_measurable(lesion),
    }


def build_report(
    timepoints: Sequence[TimepointInput],
    *,
    organ_by_lesion: Mapping[str, str] | None = None,
    kind_by_lesion: Mapping[str, str] | None = None,
    default_organ: str = "lesion",
) -> dict:
    """Build the structured report; the first timepoint is baseline."""
    timepoints = list(timepoints)
    if not timepoints:
        raise ReportError("at least one timepoint is required")
    labels = [tp.label for tp in timepoints]
    if len(set(labels)) != len(labels):
        raise ReportError(f"timepoint labels must be unique: {labels}")

    organ_map = dict(organ_by_lesion or {})
    kind_map = dict(kind_by_lesion or {})

    engine_timepoints: list[Timepoint] = []
    lesion_rows: list[list[dict]] = []
    for tp in timepoints:
        lesions = []
        rows = []
        for measurement in tp.measurements:
            organ = organ_map.get(measurement.lesion_id, default_organ)
            kind = kind_map.get(measurement.lesion_id, NON_NODAL)
            lesion = as_recist_lesion(measurement, organ, kind)
            lesions.append(lesion)
            rows.append(_lesion_row(measurement, organ, kind))
        engine_timepoints.append(Timepoint(label=tp.label, lesions=lesions))
        lesion_rows.append(rows)

    targets = select_targets(engine_timepoints[0])
    records = evaluate(engine_timepoints) if targets else []
    records_by_label = {record.timepoint: record for record in records}

    report_timepoints = []
    for tp, engine_tp, rows in zip(timepoints, engine_timepoints, lesion_rows):
        record = records_by_label.get(tp.label)
        if record is None:
            report_timepoints.append({
                "label": tp.label,
                "mask_sha256": tp.mask_sha256,
                "spacing_mm": (
                    None if tp.spacing_mm is None else list(tp.spacing_mm)
                ),
                "n_lesions": len(rows),
                "n_measurable_lesions": sum(row["measurable"] for row in rows),
                "targets": [],
                "sum_mm": None,
                "category": NOT_EVALUABLE,
                "needs_confirmation": False,
                "reason": "no measurable target lesions",
                "lesions": rows,
            })
            continue
        report_timepoints.append({
            "label": tp.label,
            "mask_sha256": tp.mask_sha256,
            "spacing_mm": None if tp.spacing_mm is None else list(tp.spacing_mm),
            "n_lesions": len(rows),
            "n_measurable_lesions": sum(row["measurable"] for row in rows),
            "targets": list(targets),
            "sum_mm": record.sod_mm,
            "category": record.category,
            "needs_confirmation": record.needs_confirmation,
            "reason": record.reason,
            "lesions": rows,
        })

    return {
        "schema": SCHEMA,
        "engine_version": ENGINE_VERSION,
        "method": {
            "measurements": "engine.measure.measure_components",
            "recist_rules": "engine.recist",
        },
        "counts": {
            "n_timepoints": len(report_timepoints),
            "n_targets": len(targets),
        },
        "timepoints": report_timepoints,
    }


def _is_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_hex_digest(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def validate_report(report: dict) -> None:
    """Raise ReportError listing every structural violation."""
    errors: list[str] = []

    if not isinstance(report, dict):
        raise ReportError("report must be a dict")
    if report.get("schema") != SCHEMA:
        errors.append(f"schema must be {SCHEMA!r}")
    if not isinstance(report.get("engine_version"), str):
        errors.append("engine_version must be a string")
    method = report.get("method")
    if not isinstance(method, dict):
        errors.append("method must be a dict")

    timepoints = report.get("timepoints")
    if not isinstance(timepoints, list) or not timepoints:
        raise ReportError("timepoints must be a non-empty list")

    seen_labels = set()
    for index, tp in enumerate(timepoints):
        prefix = f"timepoints[{index}]"
        if not isinstance(tp, dict):
            errors.append(f"{prefix} must be a dict")
            continue
        label = tp.get("label")
        if not isinstance(label, str) or not label:
            errors.append(f"{prefix}.label must be a non-empty string")
        elif label in seen_labels:
            errors.append(f"{prefix}.label {label!r} is duplicated")
        else:
            seen_labels.add(label)

        category = tp.get("category")
        if category not in CATEGORIES:
            errors.append(f"{prefix}.category {category!r} not in {CATEGORIES}")
        if not isinstance(tp.get("needs_confirmation"), bool):
            errors.append(f"{prefix}.needs_confirmation must be a bool")
        if not isinstance(tp.get("reason"), str):
            errors.append(f"{prefix}.reason must be a string")

        sum_mm = tp.get("sum_mm")
        if category == NOT_EVALUABLE:
            if sum_mm is not None:
                errors.append(f"{prefix}.sum_mm must be null when {NOT_EVALUABLE}")
        elif not _is_number(sum_mm):
            errors.append(f"{prefix}.sum_mm must be a finite number")

        mask_sha = tp.get("mask_sha256")
        if mask_sha is not None and not _is_hex_digest(mask_sha):
            errors.append(f"{prefix}.mask_sha256 must be null or sha256 hex")

        spacing = tp.get("spacing_mm")
        if spacing is not None and (
            not isinstance(spacing, list)
            or len(spacing) != 3
            or not all(_is_number(step) and step > 0 for step in spacing)
        ):
            errors.append(f"{prefix}.spacing_mm must be null or three positive numbers")

        targets = tp.get("targets")
        if not isinstance(targets, list) or not all(
            isinstance(target, str) for target in targets
        ):
            errors.append(f"{prefix}.targets must be a list of lesion ids")

        lesions = tp.get("lesions")
        if not isinstance(lesions, list):
            errors.append(f"{prefix}.lesions must be a list")
            continue
        if tp.get("n_lesions") != len(lesions):
            errors.append(f"{prefix}.n_lesions does not match lesions length")
        if tp.get("n_measurable_lesions") != sum(
            1 for row in lesions if isinstance(row, dict) and row.get("measurable") is True
        ):
            errors.append(f"{prefix}.n_measurable_lesions does not match lesions")

        for lesion_index, row in enumerate(lesions):
            row_prefix = f"{prefix}.lesions[{lesion_index}]"
            if not isinstance(row, dict):
                errors.append(f"{row_prefix} must be a dict")
                continue
            if not isinstance(row.get("lesion_id"), str):
                errors.append(f"{row_prefix}.lesion_id must be a string")
            if row.get("kind") not in (NON_NODAL, NODAL):
                errors.append(f"{row_prefix}.kind is invalid")
            elif row.get("diameter_rule") != DIAMETER_RULES[row["kind"]]:
                errors.append(f"{row_prefix}.diameter_rule does not match kind")
            if not _is_number(row.get("diameter_mm")):
                errors.append(f"{row_prefix}.diameter_mm must be finite")
            if not _is_number(row.get("volume_ml")):
                errors.append(f"{row_prefix}.volume_ml must be finite")
            if not _is_int(row.get("voxel_count")):
                errors.append(f"{row_prefix}.voxel_count must be an int")
            centroid = row.get("centroid_mm")
            if not (
                isinstance(centroid, list)
                and len(centroid) == 3
                and all(_is_number(value) for value in centroid)
            ):
                errors.append(f"{row_prefix}.centroid_mm must be three numbers")
            z_range = row.get("z_range")
            if not (
                isinstance(z_range, list)
                and len(z_range) == 2
                and all(_is_int(value) for value in z_range)
                and z_range[0] <= z_range[1]
            ):
                errors.append(f"{row_prefix}.z_range must be two ascending ints")
            if not _is_int(row.get("axial_slice_z")):
                errors.append(f"{row_prefix}.axial_slice_z must be an int")
            if not isinstance(row.get("measurable"), bool):
                errors.append(f"{row_prefix}.measurable must be a bool")

    counts = report.get("counts")
    if not isinstance(counts, dict):
        errors.append("counts must be a dict")
    else:
        if counts.get("n_timepoints") != len(timepoints):
            errors.append("counts.n_timepoints does not match timepoints")
        if not _is_int(counts.get("n_targets")):
            errors.append("counts.n_targets must be an int")

    if errors:
        raise ReportError("; ".join(errors))
