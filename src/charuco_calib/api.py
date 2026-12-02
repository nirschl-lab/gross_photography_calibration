"""Small public API for code that applies a calibration made with ``gpcal``."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np

from .apply import load_calibration as _load_calibration
from .exifio import read_capture_metadata
from .images import Frame, load_image
from .undistort import CameraModel, apply_maps, build_maps, check_image_size


def load_calibration(path: str | Path, *, allow_rejected: bool = False) -> CameraModel:
    """Load ``calibration.json``. A calibration that failed its gates is refused
    (``CalibrationFileError``) unless ``allow_rejected``."""
    model, _sha = _load_calibration(Path(path), allow_rejected=allow_rejected)
    return model


def undistort_image(
    image: str | Path | np.ndarray,
    model: CameraModel,
    *,
    alpha: float = 0.0,
    interpolation: str = "lanczos4",
) -> np.ndarray:
    """Undistort one photo (a path, or a BGR array already in the calibration's frame).

    A path is read in the calibration's frame (``sensor``: EXIF rotation ignored, the
    default). ``alpha=0`` crops to valid pixels; ``alpha=1`` keeps the whole field with
    black corners. This does not run the optics checks of ``gpcal check``.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        orientation = read_capture_metadata(path).orientation
        array = load_image(path, frame=cast(Frame, model.frame), orientation=orientation)
        check_image_size(array, model, path)
    else:
        array = image
        check_image_size(array, model, Path("<array>"))
    maps = build_maps(model, alpha=alpha)
    return apply_maps(array, maps, interpolation=interpolation)
