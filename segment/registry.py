"""Segmentation backends and their licence gates.

Every backend declares its licence *before* it can run. The product path
refuses non-commercial backends (B4/RADAR/OmniLesion weights are NC);
research runs may use them. Facts frozen 2026-12-02 (BUILD-CHECKLIST §7);
re-verify before shipping.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import nibabel as nib
import numpy as np


class SegmentError(ValueError):
    """A backend contract or mask-schema violation."""


class LicenceError(SegmentError):
    """The backend licence forbids this use."""


@dataclass(frozen=True)
class BackendInfo:
    name: str
    version: str
    licence: str
    commercial_ok: bool
    source: str
    notes: str = ""


_KNOWN: dict[str, BackendInfo] = {
    "precomputed": BackendInfo(
        name="precomputed",
        version="n/a",
        licence="producer's licence (record it with the mask)",
        commercial_ok=True,
        source="user-supplied NIfTI mask",
        notes="external model run (e.g. FLARE eval); licence travels with the mask",
    ),
    "omnilesion": BackendInfo(
        name="omnilesion",
        version="FLARE 2026 release",
        licence="Apache-2.0 code; CC BY-NC 4.0 weights",
        commercial_ok=False,
        source="github.com/Nucleo-Research/omnilesion",
        notes="public weights not downloadable as of 2026-12-02; NC blocks product use",
    ),
    "total_segmentator": BackendInfo(
        name="total_segmentator",
        version=">=2",
        licence="Apache-2.0",
        commercial_ok=True,
        source="github.com/wasserth/TotalSegmentator",
        notes="verify weight licence before shipping",
    ),
    "radar": BackendInfo(
        name="radar",
        version="Science 2026 release",
        licence="CC BY-NC-SA 4.0 (code and weights)",
        commercial_ok=False,
        source="huggingface.co/Alibaba-DAMO-Academy/RADAR",
        notes="research oracle only (quarantined)",
    ),
}


def backend_info(name: str) -> BackendInfo:
    try:
        return _KNOWN[name]
    except KeyError as exc:
        raise SegmentError(
            f"unknown backend {name!r}; known: {sorted(_KNOWN)}"
        ) from exc


def ensure_allowed(info: BackendInfo, *, product: bool) -> None:
    if product and not info.commercial_ok:
        raise LicenceError(
            f"backend {info.name!r} licence forbids product use: {info.licence} "
            f"(source: {info.source})"
        )


@dataclass(frozen=True)
class SegmentationResult:
    mask: np.ndarray
    confidence: np.ndarray | None
    info: BackendInfo


class Segmenter(Protocol):
    info: BackendInfo

    def segment(self, volume_hu, spacing_mm, affine) -> SegmentationResult: ...


class PrecomputedMaskBackend:
    """Load a mask produced by an external model run (FLARE/OmniLesion eval path)."""

    def __init__(self, mask_path: Path, *, info: BackendInfo | None = None):
        self.mask_path = Path(mask_path)
        self.info = info or backend_info("precomputed")

    def segment(self, volume_hu, spacing_mm, affine) -> SegmentationResult:
        if not self.mask_path.exists():
            raise SegmentError(f"mask not found: {self.mask_path}")
        image = nib.load(str(self.mask_path))
        mask = np.asanyarray(image.dataobj)
        volume = np.asarray(volume_hu)
        if mask.shape != volume.shape:
            raise SegmentError(
                f"mask shape {mask.shape} != volume shape {volume.shape}"
            )
        mask_affine = np.asarray(image.affine)
        if not np.all(np.isfinite(mask_affine)):
            raise SegmentError("mask affine contains non-finite values")
        if not np.allclose(mask_affine, np.asarray(affine), atol=1e-3):
            raise SegmentError("mask affine differs from volume affine (misregistered)")
        return SegmentationResult(mask=mask.astype(bool), confidence=None, info=self.info)
