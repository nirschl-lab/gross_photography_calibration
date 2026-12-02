# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/undistort.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/undistort.py. Local changes: UPSTREAM.md.
"""Undistortion of images and points using a saved calibration."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

INTERPOLATIONS: dict[str, int] = {
    "nearest": cv2.INTER_NEAREST,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "lanczos4": cv2.INTER_LANCZOS4,
}


class CalibrationFileError(ValueError):
    """Raised when a calibration file is missing fields or is inconsistent."""


@dataclass(frozen=True)
class CameraModel:
    """The parts of a calibration file needed to rectify an image."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]  # (width, height)
    frame: str
    source: dict[str, Any]

    @classmethod
    def from_json(cls, path: Path) -> CameraModel:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            # unreadable JSON is an input error (exit 2).
            raise CalibrationFileError(f"{path}: not readable as JSON ({exc})") from exc
        try:
            camera = data["camera"]
            matrix = np.asarray(camera["camera_matrix"], dtype=np.float64)
            dist = np.asarray(camera["distortion_coefficients"], dtype=np.float64)
            size = tuple(int(v) for v in camera["image_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CalibrationFileError(f"{path}: not a calibration file ({exc})") from exc
        if matrix.shape != (3, 3):
            raise CalibrationFileError(f"{path}: camera_matrix must be 3x3")
        if len(size) != 2:
            raise CalibrationFileError(f"{path}: image_size must be [width, height]")
        return cls(
            camera_matrix=matrix,
            dist_coeffs=dist.reshape(1, -1),
            image_size=(size[0], size[1]),
            frame=str(data.get("image_frame", "sensor")),
            source=data,
        )


@dataclass(frozen=True)
class UndistortMaps:
    """Precomputed remap tables for one output geometry."""

    map_x: np.ndarray
    map_y: np.ndarray
    new_camera_matrix: np.ndarray
    output_size: tuple[int, int]
    roi: tuple[int, int, int, int]
    alpha: float


def build_maps(
    model: CameraModel,
    *,
    alpha: float = 0.0,
    output_size: tuple[int, int] | None = None,
    center_principal_point: bool = False,
) -> UndistortMaps:
    """Build remap tables.

    ``alpha=0`` scales the result so that every output pixel comes from valid
    source data; ``alpha=1`` retains every source pixel and leaves black
    borders. Intermediate values interpolate.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
    size = output_size or model.image_size
    new_matrix, roi = cv2.getOptimalNewCameraMatrix(
        model.camera_matrix,
        model.dist_coeffs,
        model.image_size,
        alpha,
        size,
        center_principal_point,
    )
    map_x, map_y = cv2.initUndistortRectifyMap(
        model.camera_matrix,
        model.dist_coeffs,
        None,
        new_matrix,
        size,
        cv2.CV_32FC1,
    )
    rx, ry, rw, rh = (int(v) for v in roi)
    return UndistortMaps(
        map_x=map_x,
        map_y=map_y,
        new_camera_matrix=np.asarray(new_matrix, dtype=np.float64),
        output_size=size,
        roi=(rx, ry, rw, rh),
        alpha=float(alpha),
    )


def apply_maps(
    image: np.ndarray,
    maps: UndistortMaps,
    *,
    interpolation: str = "lanczos4",
    crop_to_roi: bool = False,
) -> np.ndarray:
    """Remap one image. Interpolation defaults to Lanczos-4 for photographs."""
    if interpolation not in INTERPOLATIONS:
        raise ValueError(
            f"interpolation must be one of {sorted(INTERPOLATIONS)}; got {interpolation!r}"
        )
    result = cv2.remap(
        image,
        maps.map_x,
        maps.map_y,
        INTERPOLATIONS[interpolation],
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if crop_to_roi:
        x, y, w, h = maps.roi
        if w > 0 and h > 0:
            result = result[y : y + h, x : x + w]
        else:
            logger.warning("empty ROI from getOptimalNewCameraMatrix; skipping crop")
    return result


def export_maps(
    stem: Path,
    maps: UndistortMaps,
    model: CameraModel,
    *,
    formats: tuple[str, ...] = ("npz", "yml"),
) -> list[Path]:
    """Write the rectification maps and the new camera matrix without applying them.

    Two artefacts are produced for downstream tools that do their own
    resampling:

    * ``<stem>.npz`` -- the full ``map_x`` / ``map_y`` remap tables plus every
      scalar needed to reproduce them.
    * ``<stem>.yml`` -- an OpenCV ``FileStorage`` file with the compact recipe
      (``camera_matrix``, ``distortion_coefficients``, ``new_camera_matrix``,
      image size, ``alpha``, ``roi``, ``frame``). The dense maps are *not*
      written here: at 45 MP each table is ~180 MB and a text ``FileStorage``
      dump of it is impractical. Rebuild them with
      ``cv2.initUndistortRectifyMap`` from the recipe, which is bit-exact.

    Returns the paths written.
    """
    stem = Path(stem)
    written: list[Path] = []
    stem.parent.mkdir(parents=True, exist_ok=True)
    width, height = maps.output_size

    if "npz" in formats:
        npz_path = stem.with_suffix(".npz")
        np.savez_compressed(
            npz_path,
            map_x=maps.map_x,
            map_y=maps.map_y,
            camera_matrix=model.camera_matrix,
            distortion_coefficients=np.asarray(model.dist_coeffs).reshape(-1),
            new_camera_matrix=maps.new_camera_matrix,
            image_size=np.asarray([width, height], dtype=np.int32),
            roi=np.asarray(maps.roi, dtype=np.int32),
            alpha=np.asarray([maps.alpha], dtype=np.float64),
            frame=np.asarray(model.frame),
        )
        written.append(npz_path)

    if "yml" in formats:
        yml_path = stem.with_suffix(".yml")
        fs = cv2.FileStorage(str(yml_path), cv2.FILE_STORAGE_WRITE)
        try:
            fs.write("image_width", int(width))
            fs.write("image_height", int(height))
            fs.write("frame", str(model.frame))
            fs.write("camera_matrix", np.asarray(model.camera_matrix, dtype=np.float64))
            fs.write(
                "distortion_coefficients",
                np.asarray(model.dist_coeffs, dtype=np.float64).reshape(1, -1),
            )
            fs.write("new_camera_matrix", np.asarray(maps.new_camera_matrix, dtype=np.float64))
            fs.write("alpha", float(maps.alpha))
            fs.write("roi", np.asarray(maps.roi, dtype=np.int32).reshape(1, 4))
        finally:
            fs.release()
        written.append(yml_path)

    return written


def undistort_points(
    points: np.ndarray, model: CameraModel, new_camera_matrix: np.ndarray | None = None
) -> np.ndarray:
    """Map measured pixel coordinates into the rectified image."""
    array = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    target = model.camera_matrix if new_camera_matrix is None else new_camera_matrix
    return cv2.undistortPoints(array, model.camera_matrix, model.dist_coeffs, P=target).reshape(
        -1, 2
    )


def check_image_size(image: np.ndarray, model: CameraModel, path: Path) -> None:
    """Fail loudly when an image does not match the calibrated geometry."""
    size = (int(image.shape[1]), int(image.shape[0]))
    if size != model.image_size:
        raise CalibrationFileError(
            f"{path.name}: image is {size[0]}x{size[1]} but the calibration is for "
            f"{model.image_size[0]}x{model.image_size[1]} in the '{model.frame}' frame. "
            "Check --frame, cropping, and in-camera resizing."
        )
