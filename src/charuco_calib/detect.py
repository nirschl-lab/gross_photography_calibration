# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/detect.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/detect.py. Local changes: UPSTREAM.md.
"""ChArUco detection tuned for high-resolution stills.

OpenCV's default ``DetectorParameters`` assume roughly VGA-to-2 MP inputs. The
adaptive-threshold window is specified in pixels (3 to 23, step 10), which on a
45 MP frame is smaller than a single marker module and makes marker
segmentation sensitive to uneven copy-stand illumination. Scaling the window
with the image size fixes that; see ``docs/detector_tuning.md`` for the measured
effect on the supplied frame.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .geometry import BoardSpec

logger = logging.getLogger(__name__)

#: Image dimension (px) at which OpenCV's default window sizes are appropriate.
REFERENCE_LONG_EDGE_PX = 1600.0
MAX_WINDOW_SCALE = 8


@dataclass(frozen=True)
class Detection:
    """ChArUco corners found in one image."""

    path: Path
    image_size: tuple[int, int]  # (width, height)
    corners: np.ndarray  # (N, 1, 2) float32, image coordinates
    ids: np.ndarray  # (N, 1) int32, ChArUco corner ids
    n_markers: int

    @property
    def n_corners(self) -> int:
        return int(self.ids.shape[0])

    @property
    def points(self) -> np.ndarray:
        return self.corners.reshape(-1, 2)


def window_scale(image_size: tuple[int, int]) -> int:
    """Integer factor by which to enlarge the adaptive-threshold window."""
    longest = max(image_size)
    return int(np.clip(round(longest / REFERENCE_LONG_EDGE_PX), 1, MAX_WINDOW_SCALE))


def detector_parameters(
    image_size: tuple[int, int],
    *,
    scale: int | None = None,
    min_marker_perimeter_rate: float | None = None,
) -> cv2.aruco.DetectorParameters:
    """Detector parameters scaled to the image resolution."""
    params = cv2.aruco.DetectorParameters()
    factor = window_scale(image_size) if scale is None else int(scale)
    if factor < 1:
        raise ValueError(f"window scale must be >= 1; got {factor}")
    params.adaptiveThreshWinSizeMin = 3 * factor
    params.adaptiveThreshWinSizeMax = 23 * factor
    params.adaptiveThreshWinSizeStep = 10 * factor
    # Subpixel refinement of the ArUco quad corners improves marker acceptance;
    # the ChArUco chessboard corners are refined separately by CharucoDetector.
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    if min_marker_perimeter_rate is not None:
        params.minMarkerPerimeterRate = float(min_marker_perimeter_rate)
    return params


def make_detector(
    spec: BoardSpec,
    image_size: tuple[int, int],
    *,
    scale: int | None = None,
    min_marker_perimeter_rate: float | None = None,
) -> cv2.aruco.CharucoDetector:
    """Build a CharucoDetector for ``spec`` at a given image resolution."""
    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = True
    return cv2.aruco.CharucoDetector(
        spec.build(),
        charuco_params,
        detector_parameters(
            image_size,
            scale=scale,
            min_marker_perimeter_rate=min_marker_perimeter_rate,
        ),
    )


def detect(
    gray: np.ndarray,
    detector: cv2.aruco.CharucoDetector,
    path: Path,
) -> Detection | None:
    """Detect the board in a single-channel image. ``None`` if nothing usable."""
    if gray.ndim != 2:
        raise ValueError(f"expected a single-channel image; got shape {gray.shape}")
    corners, ids, _, marker_ids = detector.detectBoard(gray)
    if ids is None or corners is None or len(ids) == 0:
        return None
    return Detection(
        path=Path(path),
        image_size=(int(gray.shape[1]), int(gray.shape[0])),
        corners=np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2),
        ids=np.asarray(ids, dtype=np.int32).reshape(-1, 1),
        n_markers=0 if marker_ids is None else len(marker_ids),
    )


def draw_overlay(
    image: np.ndarray,
    detection: Detection,
    *,
    max_width: int | None = 2000,
) -> np.ndarray:
    """Return a BGR overlay of detected ChArUco corners, optionally downscaled."""
    overlay = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    cv2.aruco.drawDetectedCornersCharuco(overlay, detection.corners, detection.ids, (0, 0, 255))
    radius = max(2, overlay.shape[1] // 400)
    for (x, y), corner_id in zip(detection.points, detection.ids.reshape(-1), strict=True):
        cv2.putText(
            overlay,
            str(int(corner_id)),
            (int(x) + radius, int(y) - radius),
            cv2.FONT_HERSHEY_SIMPLEX,
            overlay.shape[1] / 3000.0,
            (0, 255, 255),
            max(1, overlay.shape[1] // 1500),
            cv2.LINE_AA,
        )
    if max_width and overlay.shape[1] > max_width:
        factor = max_width / overlay.shape[1]
        overlay = cv2.resize(overlay, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return overlay


def detection_summary(detection: Detection, spec: BoardSpec) -> dict[str, Any]:
    """Per-image detection counts and framing, for the calibration report."""
    points = detection.points
    width, height = detection.image_size
    return {
        "file": detection.path.name,
        "charuco_corners": detection.n_corners,
        "expected_charuco_corners": spec.n_corners,
        "aruco_markers": detection.n_markers,
        "expected_aruco_markers": spec.n_markers,
        "centroid_normalized": [
            float(points[:, 0].mean() / width),
            float(points[:, 1].mean() / height),
        ],
        "bbox_normalized": [
            float(points[:, 0].min() / width),
            float(points[:, 1].min() / height),
            float(points[:, 0].max() / width),
            float(points[:, 1].max() / height),
        ],
    }
