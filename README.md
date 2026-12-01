# Nucleo Capability Build

Memory layer (longitudinal lesion tracking) and audited RECIST measurement for the Nucleo oncology CT agent.

## Documents

- [Benchmark register](docs/BENCHMARK-REGISTER.md) — gates B1–B12, rules of evidence
- [Build checklist](docs/BUILD-CHECKLIST.md) — phases, kill gates, NOW list

## Status (2026-12-02)

Phase 0 + Phase 1 ingest + Phase 3 rules layer:

- repo skeleton, CI workflow, licence-quarantine test
- DICOM series → HU NIfTI ingest with geometry rejection, QA report and manifest (`ingest/dicom.py`); contrast phase detected from description/agent tags with evidence, `--phase` manual override; presence-only PHI scan recorded in the manifest
- segmentation runner: licence-gated backends, mask post-processing, provenance sidecar, QA (`segment/`)
- RECIST 1.1 rules engine (`engine/recist.py`) with unit tests
- mask → axial diameter / volume measurement (`engine/measure.py`) with unit tests
- per-number audit trail (`engine/audit.py`): lesion → mask hash → slice range → method version; sidecar and audit share one canonical mask hash
- determinism test (`tests/test_determinism.py`): full chain rerun → identical mask bytes, numbers and audit JSON (P8-1)
- structured report (`report/structured.py`): `nucleo.report/1` with engine-sourced lesion rows, target selection, sum of diameters and RECIST categories; strict validator (P7-1)
- markdown renderer (`report/render.py`): prints report values verbatim, no rounding or arithmetic, deterministic (P7-2)
- report integrity (`report/integrity.py`): schema check, then every numeral outside backticks must equal a report value; added/altered/rounded numerals caught (P7-4, B10-T1/T2)
- per-case audit trail (`trail/case.py`): manifest → sidecar → audit → report in one sha256-chained JSON, cross-checked number-for-number, `--verify` recomputes offline (P8-2, B11)
- version registry (`registry/build.py`, `docs/CHANGE-CONTROL.md`): engine, method, schemas, packages, model licence states and data states pinned; drift check fails a stale registry (P8-3, B11-T3)
- intended-use statement v1 (`docs/regulatory/INTENDED-USE.md`): claim boundary and unproven-claims table, existence checked by the registry (P8-4, B12)
- risk register v1 (`docs/regulatory/RISK-REGISTER.md`): 14 failure modes with detection, mitigation and status (P8-5, B12)
- data-governance SOP v1 (`docs/regulatory/DATA-GOVERNANCE.md`): categories, roles, de-identification steps (automated vs manual), agreement minimum terms, gaps (P8-6, B12)
- predicate/strategy note v1 (`docs/regulatory/PREDICATE-STRATEGY.md`), licence register (`docs/LICENCES.md`): provisional framing and evidence map, all referenced docs existence-checked by the registry (P8-7, C0-1/C0-3)
- hand-case differential (`tests/test_hand_cases.py`, `docs/HAND-CASE-DIFFERENTIAL.md`): 5 worked cases 5/5 — caught and fixed two engine divergences (nadir PD precedence, voxel-edge diameters; engine 0.3.1)
- B4 noise-floor harness (`eval/noise_floor.py`): same-day repeat pairs → p95 spurious change → PASS/FAIL, with per-pair audit
- B1/B2 metric harness (`eval/lesion_metrics.py`): DSC, NSD @2 mm, component-touch recall/precision, empty rate
- B3 agreement harness (`eval/agreement.py`): Bland–Altman bias/95% LoA, median absolute error, ICC(2,1), mechanical gate, `INSUFFICIENT` under 30 pairs
- internal methods note (`docs/METHODS.md`): pipeline, constants and worked numbers with provenance blocks; measured quantities explicitly absent — 204 tests total
- next: data-blocked — RIDER (N-4), FLARE (N-5), radiologist reference (N-6), GPU env (P0-7), or a PACS endpoint (P8-8)

## Run tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

## Ground rules

- **R1** — every claimed number carries provenance (`docs/provenance-template.md`)
- **R2** — no self-graded accuracy claims; external reference required
- **R3** — research-only code lives in `research/` and is never imported by product modules
