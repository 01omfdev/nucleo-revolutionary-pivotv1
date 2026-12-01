"""Run one segmentation backend over one case: post-process, QA, write mask.

Mask schema (P2-2): uint8 {0, 1}, same shape and affine as the input
volume, plus `<prefix>.mask.json` carrying input hash, mask-array hash,
backend name/version/licence, post-processing thresholds, QA, engine
version, code commit and UTC date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from engine import __version__ as ENGINE_VERSION
from engine.audit import mask_sha256
from segment.registry import (
    BackendInfo,
    LicenceError,
    PrecomputedMaskBackend,
    SegmentError,
    Segmenter,
    backend_info,
    ensure_allowed,
)

HU_MIN_PLAUSIBLE = -1100.0
HU_MAX_PLAUSIBLE = 4000.0
CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class Volume:
    data: np.ndarray
    spacing_mm: tuple[float, float, float]
    affine: np.ndarray
    path: Path


def load_volume(path: Path) -> Volume:
    path = Path(path)
    if not path.exists():
        raise SegmentError(f"volume not found: {path}")
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj, dtype=np.float32)
    if data.ndim != 3:
        raise SegmentError(f"volume must be 3-D (z, y, x), got shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise SegmentError("volume contains non-finite values")
    zooms = image.header.get_zooms()[:3]
    spacing = (float(zooms[2]), float(zooms[1]), float(zooms[0]))
    if any(step <= 0 for step in spacing):
        raise SegmentError(f"non-positive voxel spacing: {spacing}")
    return Volume(
        data=data,
        spacing_mm=spacing,
        affine=np.asarray(image.affine, dtype=float),
        path=path,
    )


def _voxel_ml(spacing_mm: tuple[float, float, float]) -> float:
    return spacing_mm[0] * spacing_mm[1] * spacing_mm[2] / 1000.0


def clean_mask(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    confidence: np.ndarray | None = None,
    min_confidence: float = 0.5,
    min_component_ml: float = 0.0,
) -> tuple[np.ndarray, dict]:
    work = np.asarray(mask).astype(bool)
    stats = {
        "voxels_before": int(work.sum()),
        "confidence_threshold": None,
        "components_removed": 0,
    }
    if confidence is not None:
        conf = np.asarray(confidence)
        if conf.shape != work.shape:
            raise SegmentError(
                f"confidence shape {conf.shape} != mask shape {work.shape}"
            )
        work = work & (conf >= float(min_confidence))
        stats["confidence_threshold"] = float(min_confidence)
    if min_component_ml > 0.0:
        labeled, count = ndimage.label(work, structure=CONNECTIVITY_26)
        sizes = np.bincount(labeled.ravel())
        keep = [
            label
            for label in range(1, count + 1)
            if sizes[label] * _voxel_ml(spacing_mm) >= min_component_ml
        ]
        work = np.isin(labeled, keep)
        stats["components_removed"] = int(count - len(keep))
    stats["voxels_after"] = int(work.sum())
    return work, stats


def _component_volumes_ml(
    mask: np.ndarray, spacing_mm: tuple[float, float, float]
) -> list[float]:
    labeled, count = ndimage.label(mask, structure=CONNECTIVITY_26)
    if count == 0:
        return []
    sizes = np.bincount(labeled.ravel())[1:]
    voxel_ml = _voxel_ml(spacing_mm)
    return sorted((float(size) * voxel_ml for size in sizes), reverse=True)


def _touches_border(mask: np.ndarray) -> bool:
    return bool(
        mask[0].any() or mask[-1].any()
        or mask[:, 0].any() or mask[:, -1].any()
        or mask[:, :, 0].any() or mask[:, :, -1].any()
    )


def qa_report(
    volume: Volume,
    mask: np.ndarray,
    confidence: np.ndarray | None,
    info: BackendInfo,
    postprocess: dict,
    *,
    max_lesion_ml: float = 5000.0,
) -> dict:
    voxel_count = int(mask.sum())
    components = _component_volumes_ml(mask, volume.spacing_mm)
    warnings: list[str] = []

    hu_inside = None
    confidence_stats = None
    if voxel_count:
        values = volume.data[mask]
        percentiles = np.percentile(values, [5.0, 95.0])
        hu_inside = {
            "mean": float(values.mean()),
            "min": float(values.min()),
            "max": float(values.max()),
            "p05": float(percentiles[0]),
            "p95": float(percentiles[1]),
        }
        if hu_inside["min"] < HU_MIN_PLAUSIBLE or hu_inside["max"] > HU_MAX_PLAUSIBLE:
            warnings.append(
                f"HU range [{hu_inside['min']:.1f}, {hu_inside['max']:.1f}] "
                "outside CT plausibility"
            )
        if confidence is not None:
            conf = np.asarray(confidence, dtype=np.float32)[mask]
            confidence_stats = {
                "min": float(conf.min()),
                "max": float(conf.max()),
                "mean": float(conf.mean()),
                "p05": float(np.percentile(conf, 5.0)),
            }
    else:
        warnings.append("empty mask: no lesion voxels")

    largest = components[0] if components else 0.0
    if largest > max_lesion_ml:
        warnings.append(
            f"largest component {largest:.1f} mL exceeds sanity cap {max_lesion_ml:g} mL"
        )
    if voxel_count and _touches_border(mask):
        warnings.append("mask touches the volume border (lesion may be clipped)")

    return {
        "backend": {
            "name": info.name,
            "version": info.version,
            "licence": info.licence,
            "commercial_ok": info.commercial_ok,
        },
        "empty": voxel_count == 0,
        "voxel_count": voxel_count,
        "total_volume_ml": float(voxel_count * _voxel_ml(volume.spacing_mm)),
        "n_components": len(components),
        "largest_component_ml": float(largest),
        "components_ml": components[:5],
        "hu_inside": hu_inside,
        "confidence": confidence_stats,
        "postprocess": postprocess,
        "warnings": warnings,
    }


def aggregate_qa(reports: list[dict]) -> dict:
    n = len(reports)
    if n == 0:
        return {
            "n_cases": 0,
            "empty_cases": 0,
            "empty_rate": 0.0,
            "mean_components": 0.0,
            "mean_total_ml": 0.0,
        }
    empty = sum(1 for report in reports if report["empty"])
    return {
        "n_cases": n,
        "empty_cases": empty,
        "empty_rate": empty / n,
        "mean_components": sum(r["n_components"] for r in reports) / n,
        "mean_total_ml": sum(r["total_volume_ml"] for r in reports) / n,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _code_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip() or "no-commit"
    except (OSError, subprocess.CalledProcessError):
        return "no-commit"


def run_case(
    volume_path: Path,
    backend: Segmenter,
    out_prefix: Path,
    *,
    product: bool = False,
    min_confidence: float = 0.5,
    min_component_ml: float = 0.05,
    max_lesion_ml: float = 5000.0,
) -> dict:
    ensure_allowed(backend.info, product=product)
    volume = load_volume(volume_path)
    result = backend.segment(volume.data, volume.spacing_mm, volume.affine)
    if np.shape(result.mask) != volume.data.shape:
        raise SegmentError(
            f"backend mask shape {np.shape(result.mask)} != volume {volume.data.shape}"
        )
    confidence = (
        None
        if result.confidence is None
        else np.asarray(result.confidence, dtype=np.float32)
    )
    if confidence is not None and confidence.shape != volume.data.shape:
        raise SegmentError(
            f"confidence shape {confidence.shape} != volume {volume.data.shape}"
        )

    mask, postprocess = clean_mask(
        result.mask,
        volume.spacing_mm,
        confidence=confidence,
        min_confidence=min_confidence,
        min_component_ml=min_component_ml,
    )
    postprocess = {**postprocess, "min_component_ml": float(min_component_ml)}
    qa = qa_report(
        volume, mask, confidence, result.info, postprocess,
        max_lesion_ml=max_lesion_ml,
    )

    prefix = Path(out_prefix)
    mask_path = Path(str(prefix) + ".mask.nii.gz")
    report_path = Path(str(prefix) + ".mask.json")
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    image = nib.Nifti1Image(mask.astype(np.uint8), volume.affine)
    image.header.set_xyzt_units("mm")
    image.to_filename(str(mask_path))

    digest = mask_sha256(
        mask, spacing_mm=volume.spacing_mm, affine=volume.affine
    )
    sidecar = {
        "schema": "nucleo.mask/1",
        "backend": asdict(result.info),
        "input": {"name": volume.path.name, "sha256": _file_sha256(volume.path)},
        "mask": {
            "name": mask_path.name,
            "sha256": digest,
            "dtype": "uint8",
            "values": [0, 1],
            "shape": list(mask.shape),
            "spacing_mm": list(volume.spacing_mm),
        },
        "postprocess": postprocess,
        "qa": qa,
        "engine_version": ENGINE_VERSION,
        "code_commit": _code_commit(),
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    report_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    return {
        "mask_path": str(mask_path),
        "report_path": str(report_path),
        "qa": qa,
        "mask_array_sha256": digest,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="segment.run",
        description="Run a segmentation backend on one case (Phase 2)",
    )
    parser.add_argument("--volume", required=True, type=Path, help="HU NIfTI (ingest output)")
    parser.add_argument("--backend", required=True)
    parser.add_argument("--mask", type=Path, help="mask NIfTI when --backend precomputed")
    parser.add_argument("--out", required=True, type=Path, help="output prefix")
    parser.add_argument("--product", action="store_true",
                        help="refuse non-commercial backends")
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--min-component-ml", type=float, default=0.05)
    parser.add_argument("--max-lesion-ml", type=float, default=5000.0)
    args = parser.parse_args(argv)

    try:
        info = backend_info(args.backend)
    except SegmentError as exc:
        print(exc)
        return 1
    if args.backend != "precomputed":
        print(
            f"backend {args.backend!r}: no local runner installed. Run it externally "
            "and pass its mask with --backend precomputed."
        )
        return 4
    if args.mask is None:
        print("--mask is required for --backend precomputed")
        return 1

    backend = PrecomputedMaskBackend(args.mask, info=info)
    try:
        result = run_case(
            args.volume, backend, args.out,
            product=args.product,
            min_confidence=args.min_confidence,
            min_component_ml=args.min_component_ml,
            max_lesion_ml=args.max_lesion_ml,
        )
    except LicenceError as exc:
        print(f"licence blocked: {exc}")
        return 3

    print(json.dumps(
        {"mask": result["mask_path"], "report": result["report_path"],
         "mask_array_sha256": result["mask_array_sha256"], **result["qa"]},
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
