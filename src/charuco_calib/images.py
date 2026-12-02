# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/images.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/images.py. Local changes: UPSTREAM.md.
"""Image loading with an explicit, recorded reference frame.

``cv2.imread`` silently applies the EXIF Orientation tag. For a Nikon file
tagged "Rotate 90 CW" this returns a transposed array, so the same file yields
either 8256x5504 or 5504x8256 depending on a flag most callers never set. A
camera matrix is only meaningful in one of those frames, so the frame is chosen
explicitly here and recorded in the calibration file.

``sensor`` is the default. On a copy stand the camera points down and the body's
orientation sensor is unreliable, so the Orientation tag can differ between
otherwise identical frames; working in sensor coordinates removes that as a
source of error and produces intrinsics that transfer to every image the body
takes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .exifio import orientation_steps

logger = logging.getLogger(__name__)

Frame = Literal["sensor", "upright"]
FRAMES: tuple[str, ...] = ("sensor", "upright")

#: Camera raw formats read through rawpy (LibRaw), installed with the ``raw`` extra.
#: NEF and DNG are tested; the others are read by LibRaw but untested here.
RAW_SUFFIXES = {".nef", ".dng", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".tif", ".tiff", ".png"} | RAW_SUFFIXES


def list_images(directory: Path) -> list[Path]:
    """Return sorted image files in ``directory`` (non-recursive)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory")
    paths = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"no images with suffixes {sorted(IMAGE_SUFFIXES)} in {directory}")
    return paths


def source_format(path: Path) -> str:
    """``raw`` for camera raw files, ``rgb`` otherwise (calibrate in the photos' format)."""
    return "raw" if Path(path).suffix.lower() in RAW_SUFFIXES else "rgb"


def _load_raw_bgr(path: Path) -> np.ndarray:
    """Demosaic a camera raw file in the sensor frame (no rotation), 8-bit, camera white balance.

    Needs the ``raw`` extra (rawpy). The raw frame is larger than the in-camera JPEG
    (the JPEG is cropped), so raw and JPEG need separate calibrations.
    """
    try:
        import rawpy
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise OSError(
            f"{path.name}: reading camera raw files needs the 'raw' extra (pip install 'gross-photography-calibration[raw]')"
        ) from exc
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(user_flip=0, use_camera_wb=True, no_auto_bright=True, output_bps=8)
    return np.ascontiguousarray(rgb[:, :, ::-1])


def to_upright(image: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF Orientation to pixel data already in the sensor frame."""
    rotations, mirrored = orientation_steps(orientation)
    if mirrored:
        image = np.ascontiguousarray(image[:, ::-1])
    if rotations:
        image = np.ascontiguousarray(np.rot90(image, k=rotations))
    return image


def load_image(path: Path, frame: Frame = "sensor", orientation: int = 1) -> np.ndarray:
    """Load a BGR image in the requested frame.

    ``orientation`` is ignored for ``frame="sensor"`` and is required to be the
    file's EXIF Orientation for ``frame="upright"``.
    """
    if frame not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}; got {frame!r}")
    image: np.ndarray | None
    if Path(path).suffix.lower() in RAW_SUFFIXES:
        image = _load_raw_bgr(Path(path))
    else:
        image = cv2.imread(str(path), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"could not decode image: {path}")
    if frame == "upright":
        image = to_upright(image, orientation)
    return image


def load_gray(path: Path, frame: Frame = "sensor", orientation: int = 1) -> np.ndarray:
    """Load a single-channel image in the requested frame."""
    return cv2.cvtColor(load_image(path, frame=frame, orientation=orientation), cv2.COLOR_BGR2GRAY)


def size_wh(image: np.ndarray) -> tuple[int, int]:
    """Return (width, height), the order OpenCV calibration functions expect."""
    return int(image.shape[1]), int(image.shape[0])
