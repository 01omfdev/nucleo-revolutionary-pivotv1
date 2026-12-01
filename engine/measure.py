"""Mask -> per-lesion measurements.

Conventions (fixed, see docs/BENCHMARK-REGISTER.md B3):
- Arrays are (z, y, x); spacing_mm = (sz, sy, sx) in the same axis order.
- Axial plane = axes (1, 2). Diameters are measured in the axial plane only,
  as RECIST requires; the 3D z extent is never used as a diameter.
- Volume = voxel count x voxel volume (mm3 -> mL).
- Diameters use voxel edges: each voxel contributes its four in-plane
  corners, so 10 voxels at 1 mm spacing measure 10 mm, matching the volume
  convention (full voxel extents, not centre-to-centre).
- Components: 26-connectivity. Lesion IDs are assigned deterministically:
  sort by volume (descending), then centroid (z, y, x ascending), then
  `cc_0001`, `cc_0002`, ...
- Nodal short axis: extent perpendicular to the long axis in the slice of
  maximal cross-section. Non-nodal lesions use the axial longest diameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.distance import cdist

from engine.recist import NODAL, Lesion

CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class ComponentMeasurement:
    lesion_id: str
    voxel_count: int
    volume_ml: float
    axial_diameter_mm: float
    axial_short_axis_mm: float
    axial_slice_z: int
    z_range: tuple[int, int]
    centroid_mm: tuple[float, float, float]


def _slice_long_short(
    points: np.ndarray, spacing_yx: tuple[float, float]
) -> tuple[float, float]:
    """Longest in-plane extent and the extent perpendicular to it (mm).

    `points` are voxel centres; each voxel is expanded to its four corners so
    the extent runs edge to edge (voxel-edge convention).
    """
    if len(points) < 1:
        return 0.0, 0.0
    half_y, half_x = spacing_yx[0] / 2.0, spacing_yx[1] / 2.0
    corners = []
    for dy in (-half_y, half_y):
        for dx in (-half_x, half_x):
            corners.append(points + np.array([dy, dx]))
    points = np.unique(np.vstack(corners), axis=0)
    if len(points) < 2:
        return 0.0, 0.0
    try:
        hull = ConvexHull(points)
        pts = points[hull.vertices]
    except QhullError:
        pts = points
    if len(pts) < 2:
        return 0.0, 0.0

    distances = cdist(pts, pts)
    i, j = np.unravel_index(int(np.argmax(distances)), distances.shape)
    long_axis = float(distances[i, j])

    axis = pts[j] - pts[i]
    norm = float(np.linalg.norm(axis))
    if norm == 0.0:
        return 0.0, 0.0
    unit = axis / norm
    perpendicular = np.array([-unit[1], unit[0]])
    projections = pts @ perpendicular
    short_axis = float(projections.max() - projections.min())
    return long_axis, min(short_axis, long_axis)


def measure_components(
    mask: np.ndarray,
    spacing_mm: tuple[float, float, float],
    min_volume_ml: float = 0.0,
) -> list[ComponentMeasurement]:
    array = np.asarray(mask)
    if array.ndim != 3:
        raise ValueError("mask must be 3-D (z, y, x)")
    spacing = tuple(float(s) for s in spacing_mm)
    if len(spacing) != 3 or any(s <= 0 for s in spacing):
        raise ValueError("spacing_mm must be three positive numbers (sz, sy, sx)")

    labeled, count = ndimage.label(array.astype(bool), structure=CONNECTIVITY_26)
    voxel_mm3 = spacing[0] * spacing[1] * spacing[2]

    rows: list[tuple] = []
    for label in range(1, count + 1):
        coords = np.argwhere(labeled == label)
        volume_ml = len(coords) * voxel_mm3 / 1000.0
        if volume_ml < min_volume_ml:
            continue

        centroid_index = coords.mean(axis=0)
        centroid_mm = (
            float(centroid_index[0] * spacing[0]),
            float(centroid_index[1] * spacing[1]),
            float(centroid_index[2] * spacing[2]),
        )
        z_min = int(coords[:, 0].min())
        z_max = int(coords[:, 0].max())

        best_long = 0.0
        best_short = 0.0
        best_z = z_min
        for z in np.unique(coords[:, 0]):
            plane = coords[coords[:, 0] == z][:, 1:]
            points = np.column_stack(
                (plane[:, 0] * spacing[1], plane[:, 1] * spacing[2])
            )
            long_axis, short_axis = _slice_long_short(
                points, (spacing[1], spacing[2])
            )
            if long_axis > best_long:
                best_long, best_short, best_z = long_axis, short_axis, int(z)

        rows.append(
            (volume_ml, centroid_mm, len(coords), best_long, best_short, best_z,
             (z_min, z_max))
        )

    rows.sort(key=lambda row: (-row[0], row[1]))

    measurements = []
    for index, row in enumerate(rows, start=1):
        measurements.append(
            ComponentMeasurement(
                lesion_id=f"cc_{index:04d}",
                voxel_count=row[2],
                volume_ml=row[0],
                axial_diameter_mm=row[3],
                axial_short_axis_mm=row[4],
                axial_slice_z=row[5],
                z_range=row[6],
                centroid_mm=row[1],
            )
        )
    return measurements


def as_recist_lesion(
    measurement: ComponentMeasurement,
    organ: str,
    kind: str,
) -> Lesion:
    """Map a mask measurement to the RECIST engine's lesion type.

    Non-nodal lesions use the axial longest diameter; nodal lesions use the
    short axis, per RECIST 1.1.
    """
    diameter = (
        measurement.axial_short_axis_mm if kind == NODAL
        else measurement.axial_diameter_mm
    )
    return Lesion(
        lesion_id=measurement.lesion_id,
        organ=organ,
        kind=kind,
        diameter_mm=diameter,
    )
