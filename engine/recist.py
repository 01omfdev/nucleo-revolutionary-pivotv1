"""RECIST 1.1 core rules: target selection, sum of diameters, response.

Conventions (fixed once, used everywhere — see docs/BENCHMARK-REGISTER.md B3/B6):
- One measurement per lesion: longest axial diameter for non-nodal lesions,
  short axis for lymph nodes.
- Measurability: non-nodal >= 10 mm; nodal >= 15 mm short axis.
  (Assumes CT slice thickness <= 5 mm; checked at ingest.)
- Targets: deterministic greedy selection, <= 5 total, <= 2 per organ,
  ordered by descending measurement then lesion_id. A protocol may override
  with an explicit target list.
- PR uses the baseline (first timepoint); PD uses the smallest prior sum
  (nadir). New lesions always mean PD. PD is checked before PR: once a
  nadir exists, regrowth >= 20% and >= 5 mm is progression even if the sum
  is still >= 30% below baseline (P3-9 hand case H3).
- CR here is targets-only: every non-nodal target gone and every nodal target
  < 10 mm short axis. Non-target disease is out of scope (trial protocol).
- PR/CR are flagged needs_confirmation=True (confirmatory scan per protocol).

Reference: Eisenhauer EA et al., Eur J Cancer 2009;45:228-247 (RECIST 1.1).

Threshold comparisons are done on x100-scaled values (current * 100 vs
baseline * 70, current * 100 vs nadir * 120) to avoid float boundary drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

NON_NODAL = "non_nodal"
NODAL = "nodal"
KINDS = (NON_NODAL, NODAL)

NON_NODAL_MIN_MM = 10.0
NODAL_MIN_MM = 15.0
NODE_CR_MAX_MM = 10.0

MAX_TARGETS = 5
MAX_TARGETS_PER_ORGAN = 2

PR_DECREASE_FRACTION = 0.30
PD_INCREASE_FRACTION = 0.20
PD_ABS_MM = 5.0

BASELINE = "BASELINE"
CR = "CR"
PR = "PR"
SD = "SD"
PD = "PD"


@dataclass(frozen=True)
class Lesion:
    lesion_id: str
    organ: str
    kind: str
    diameter_mm: float

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown lesion kind: {self.kind!r}")
        if self.diameter_mm < 0:
            raise ValueError("diameter_mm must be >= 0")


@dataclass
class Timepoint:
    label: str
    lesions: list[Lesion]
    new_lesions: bool = False

    def by_id(self) -> dict[str, Lesion]:
        return {lesion.lesion_id: lesion for lesion in self.lesions}


@dataclass(frozen=True)
class ResponseRecord:
    timepoint: str
    sod_mm: float
    category: str
    needs_confirmation: bool
    reason: str


def is_measurable(lesion: Lesion) -> bool:
    if lesion.kind == NON_NODAL:
        return lesion.diameter_mm >= NON_NODAL_MIN_MM
    return lesion.diameter_mm >= NODAL_MIN_MM


def select_targets(baseline: Timepoint) -> list[str]:
    eligible = [lesion for lesion in baseline.lesions if is_measurable(lesion)]
    eligible.sort(key=lambda lesion: (-lesion.diameter_mm, lesion.lesion_id))
    chosen: list[str] = []
    per_organ: dict[str, int] = {}
    for lesion in eligible:
        if len(chosen) == MAX_TARGETS:
            break
        if per_organ.get(lesion.organ, 0) >= MAX_TARGETS_PER_ORGAN:
            continue
        chosen.append(lesion.lesion_id)
        per_organ[lesion.organ] = per_organ.get(lesion.organ, 0) + 1
    return chosen


def sod(target_ids: Sequence[str], timepoint: Timepoint) -> float:
    """Sum of diameters; a target absent from a timepoint counts as 0."""
    present = timepoint.by_id()
    return sum(
        present[lesion_id].diameter_mm if lesion_id in present else 0.0
        for lesion_id in target_ids
    )


def _cr_reached(target_ids: Sequence[str], timepoint: Timepoint) -> bool:
    present = timepoint.by_id()
    for lesion_id in target_ids:
        lesion = present.get(lesion_id)
        if lesion is None:
            continue
        if lesion.kind == NON_NODAL:
            if lesion.diameter_mm > 0:
                return False
        elif lesion.diameter_mm >= NODE_CR_MAX_MM:
            return False
    return True


def evaluate(
    timepoints: Sequence[Timepoint],
    target_ids: Sequence[str] | None = None,
) -> list[ResponseRecord]:
    """Evaluate a chronologically ordered study. First timepoint is baseline."""
    if not timepoints:
        raise ValueError("at least one timepoint is required")
    labels = [tp.label for tp in timepoints]
    if len(set(labels)) != len(labels):
        raise ValueError("timepoint labels must be unique")

    baseline = timepoints[0]
    targets = list(target_ids) if target_ids is not None else select_targets(baseline)
    if not targets:
        raise ValueError("no measurable target lesions")

    baseline_sod = sod(targets, baseline)
    records = [
        ResponseRecord(
            timepoint=baseline.label,
            sod_mm=baseline_sod,
            category=BASELINE,
            needs_confirmation=False,
            reason="baseline",
        )
    ]
    prior_sods: list[float] = [baseline_sod]

    for tp in timepoints[1:]:
        current = sod(targets, tp)
        nadir = min(prior_sods)

        if tp.new_lesions:
            category, reason = PD, "new_lesion"
        elif _cr_reached(targets, tp):
            category, reason = CR, "all_non_nodal_gone_and_nodes_lt_10mm"
        elif (
            nadir > 0
            and current * 100.0 >= nadir * 120.0
            and (current - nadir) >= PD_ABS_MM
        ):
            category, reason = PD, "ge_20pct_and_5mm_increase_vs_nadir"
        elif baseline_sod > 0 and current * 100.0 <= baseline_sod * 70.0:
            category, reason = PR, "ge_30pct_decrease_from_baseline"
        else:
            category, reason = SD, "neither"

        records.append(
            ResponseRecord(
                timepoint=tp.label,
                sod_mm=current,
                category=category,
                needs_confirmation=category in (CR, PR),
                reason=reason,
            )
        )
        prior_sods.append(current)

    return records
