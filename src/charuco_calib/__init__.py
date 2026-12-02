"""ChArUco camera calibration and undistortion for gross pathology photography.

Command line: ``gpcal`` (``gpcal --help``). Python, for downstream code::

    from charuco_calib import load_calibration, undistort_image

    model = load_calibration("calibration.json")   # refuses a rejected calibration
    corrected = undistort_image("photo.jpg", model)  # BGR numpy array

The calibration JSON is plain OpenCV data (``camera.camera_matrix``,
``camera.distortion_coefficients``) and can also be used without this package; see
``docs/04_calibration_json.md``.
"""

from __future__ import annotations

import cv2

__version__ = "0.1.0"

#: Minimum OpenCV version whose ``aruco`` API this package was written against.
MIN_OPENCV = (4, 8)


def _check_opencv() -> None:
    major, minor = (int(v) for v in cv2.__version__.split(".")[:2])
    if (major, minor) < MIN_OPENCV:
        raise ImportError(
            f"charuco_calib needs OpenCV >= {MIN_OPENCV[0]}.{MIN_OPENCV[1]}; "
            f"found {cv2.__version__} (CharucoDetector / matchImagePoints are 4.8+ APIs)"
        )


_check_opencv()

from .api import load_calibration, undistort_image  # noqa: E402

__all__ = ["__version__", "load_calibration", "undistort_image"]
