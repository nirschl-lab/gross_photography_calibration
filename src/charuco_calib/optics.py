# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/optics.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/optics.py. Local changes: UPSTREAM.md.
"""Check that a photo was taken with the optics a calibration was built from.

A calibration describes one body + lens + focal length (and was shot at one f-number).
Applying it to a same-resolution photo from another setup silently gives geometrically
wrong images, so the identity fields must agree. The f-number only shifts the distortion
slightly, so a difference there is reported as a warning rather than rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

# Order of ``CaptureMetadata.optics_key`` and of ``capture.optics_configurations``.
_FIELDS = ("camera model", "body serial", "lens", "focal length (mm)", "f-number")
_IDENTITY = 4  # the first four fields must agree; the f-number only warns
_FOCAL_TOLERANCE_MM = 0.01


def _same(actual: Any, calibrated: Any) -> bool:
    if isinstance(actual, (int, float)) and isinstance(calibrated, (int, float)):
        return abs(float(actual) - float(calibrated)) <= _FOCAL_TOLERANCE_MM
    return str(actual) == str(calibrated)


def _compare_one(actual: Sequence[Any], calibrated: Sequence[Any]) -> tuple[list[str], list[str]]:
    mismatches: list[str] = []
    notes: list[str] = []
    for index, name in enumerate(_FIELDS):
        have, want = actual[index], calibrated[index]
        if want is None:
            continue
        if have is None:
            notes.append(f"{name} is not in the photo's EXIF, so it was not checked")
        elif not _same(have, want):
            detail = f"{name} is {have!r} but the calibration is for {want!r}"
            if index < _IDENTITY:
                mismatches.append(detail)
            else:
                notes.append(detail)
    return mismatches, notes


def compare_optics(
    actual: Sequence[Any], calibrated: Sequence[Sequence[Any]] | None
) -> tuple[list[str], list[str]]:
    """Compare a photo's optics key with the configurations a calibration records.

    Returns ``(mismatches, notes)``. ``mismatches`` is empty when the photo matches at
    least one recorded configuration on camera model, body serial, lens and focal length
    (fields missing from the EXIF are skipped and noted). ``notes`` are warnings: an
    f-number difference, unchecked fields, or a calibration that records no optics.
    """
    if not calibrated:
        return [], ["the calibration records no optics configuration, so the photo was not checked"]
    results = [_compare_one(actual, configuration) for configuration in calibrated]
    return min(results, key=lambda result: (len(result[0]), len(result[1])))
