"""Per-number audit records for measurements (B11).

Every diameter and volume traces back to: the mask it was measured from
(sha256 over mask bytes + geometry), the slice range it spans, the axial
slice the diameter was read on, the spacing, and the method version.

Deterministic by construction: no timestamps inside the bundle, so two runs
over the same inputs produce byte-identical JSON.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from engine import __version__ as ENGINE_VERSION
from engine.measure import ComponentMeasurement, as_recist_lesion, measure_components
from engine.recist import NODAL, NON_NODAL

SCHEMA = "nucleo.audit.measurements/1"
METHOD = {
    "function": "engine.measure.measure_components",
    "recist_rules": "engine.recist",
    "version": ENGINE_VERSION,
}


class AuditError(ValueError):
    """A measurement that cannot be traced to its mask."""


def mask_sha256(
    mask: np.ndarray,
    *,
    spacing_mm: tuple[float, float, float] | None = None,
    affine: np.ndarray | None = None,
) -> str:
    """Canonical mask hash: bytes + shape + geometry (spacing or affine)."""
    array = np.ascontiguousarray(np.asarray(mask).astype(np.uint8))
    if spacing_mm is None and affine is None:
        raise AuditError("geometry required: pass spacing_mm or affine")
    geometry: dict = {}
    if spacing_mm is not None:
        spacing = tuple(float(s) for s in spacing_mm)
        if len(spacing) != 3 or any(s <= 0 for s in spacing):
            raise AuditError(f"spacing_mm must be three positive numbers: {spacing}")
        geometry["spacing_mm"] = [round(s, 6) for s in spacing]
    if affine is not None:
        geometry["affine"] = np.round(np.asarray(affine, dtype=float), 6).tolist()
    payload = {"shape": list(array.shape), "geometry": geometry}
    digest = hashlib.sha256()
    digest.update(b"nucleo-mask-v1")
    digest.update(json.dumps(payload, sort_keys=True).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class MeasurementRecord:
    lesion_id: str
    organ: str
    kind: str
    diameter_mm: float
    diameter_rule: str
    volume_ml: float
    voxel_count: int
    centroid_mm: tuple[float, float, float]
    z_range: tuple[int, int]
    axial_slice_z: int
    spacing_mm: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {
            "lesion_id": self.lesion_id,
            "organ": self.organ,
            "kind": self.kind,
            "diameter_mm": self.diameter_mm,
            "diameter_rule": self.diameter_rule,
            "volume_ml": self.volume_ml,
            "voxel_count": self.voxel_count,
            "centroid_mm": list(self.centroid_mm),
            "z_range": list(self.z_range),
            "axial_slice_z": self.axial_slice_z,
            "spacing_mm": list(self.spacing_mm),
        }


@dataclass(frozen=True)
class AuditBundle:
    schema: str
    mask_sha256: str
    shape: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    organ: str
    kind: str
    method: dict
    lesions: tuple[MeasurementRecord, ...]

    def to_dict(self) -> dict:
        return {
            "schema": self.schema,
            "mask_sha256": self.mask_sha256,
            "shape": list(self.shape),
            "spacing_mm": list(self.spacing_mm),
            "organ": self.organ,
            "kind": self.kind,
            "method": dict(self.method),
            "n_lesions": len(self.lesions),
            "lesions": [record.to_dict() for record in self.lesions],
        }


def audit_measurements(
    measurements: list[ComponentMeasurement],
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    organ: str = "lesion",
    kind: str = NON_NODAL,
    affine: np.ndarray | None = None,
) -> AuditBundle:
    if kind not in (NON_NODAL, NODAL):
        raise AuditError(f"unknown lesion kind {kind!r}")
    array = np.asarray(mask)
    if array.ndim != 3:
        raise AuditError(f"mask must be 3-D (z, y, x), got {array.shape}")
    spacing = tuple(float(s) for s in spacing_mm)
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise AuditError(f"spacing_mm must be three positive numbers: {spacing}")

    rule = "axial_short_axis_mm" if kind == NODAL else "axial_diameter_mm"
    records = []
    for measurement in measurements:
        z_min, z_max = measurement.z_range
        if not (0 <= z_min <= z_max < array.shape[0]):
            raise AuditError(
                f"{measurement.lesion_id}: z_range {measurement.z_range} outside "
                f"mask depth {array.shape[0]} (wrong mask for these measurements)"
            )
        lesion = as_recist_lesion(measurement, organ, kind)
        records.append(
            MeasurementRecord(
                lesion_id=measurement.lesion_id,
                organ=organ,
                kind=kind,
                diameter_mm=lesion.diameter_mm,
                diameter_rule=rule,
                volume_ml=measurement.volume_ml,
                voxel_count=measurement.voxel_count,
                centroid_mm=measurement.centroid_mm,
                z_range=measurement.z_range,
                axial_slice_z=measurement.axial_slice_z,
                spacing_mm=spacing,
            )
        )

    return AuditBundle(
        schema=SCHEMA,
        mask_sha256=mask_sha256(array, spacing_mm=spacing, affine=affine),
        shape=(int(array.shape[0]), int(array.shape[1]), int(array.shape[2])),
        spacing_mm=spacing,
        organ=organ,
        kind=kind,
        method=dict(METHOD),
        lesions=tuple(records),
    )


def write_bundle(bundle: AuditBundle, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle.to_dict(), indent=2), encoding="utf-8")
    return path


def _parse_spacing(text: str) -> tuple[float, float, float]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 3:
        raise AuditError(f"--spacing needs three comma-separated values: {text!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="engine.audit",
        description="Write audit records for every measurement in a mask",
    )
    parser.add_argument("--mask", required=True, type=Path, help="lesion mask NIfTI")
    parser.add_argument("--out", required=True, type=Path, help="audit JSON path")
    parser.add_argument("--organ", default="lesion")
    parser.add_argument("--kind", choices=(NON_NODAL, NODAL), default=NON_NODAL)
    parser.add_argument("--spacing", help="sz,sy,sx in mm (default: from NIfTI header)")
    parser.add_argument("--min-volume-ml", type=float, default=0.0)
    args = parser.parse_args(argv)

    try:
        import nibabel as nib
    except ImportError:  # pragma: no cover - nibabel is a pinned dependency
        print("nibabel is required for the audit CLI")
        return 1

    if not args.mask.exists():
        print(f"mask not found: {args.mask}")
        return 1
    image = nib.load(str(args.mask))
    mask = np.asanyarray(image.dataobj).astype(bool)
    if args.spacing:
        try:
            spacing = _parse_spacing(args.spacing)
        except ValueError as exc:
            print(f"error: {exc}")
            return 1
    else:
        zooms = image.header.get_zooms()[:3]
        spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))

    measurements = measure_components(mask, spacing, args.min_volume_ml)
    bundle = audit_measurements(
        measurements, mask, spacing, organ=args.organ, kind=args.kind,
        affine=np.asarray(image.affine, dtype=float),
    )
    write_bundle(bundle, args.out)
    print(json.dumps(
        {
            "out": str(args.out),
            "mask_sha256": bundle.mask_sha256,
            "n_lesions": len(bundle.lesions),
            "first": bundle.lesions[0].to_dict() if bundle.lesions else None,
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
