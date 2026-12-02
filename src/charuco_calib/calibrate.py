# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/calibrate.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/calibrate.py. Local changes: UPSTREAM.md.
"""Pinhole (Brown-Conrady) calibration from ChArUco detections.

Object/image correspondences are produced by ``CharucoBoard.matchImagePoints``
and passed to ``cv2.calibrateCameraExtended``. This is the interface OpenCV
documents for boards in 4.x; the older ``aruco.calibrateCameraCharuco`` wrapper
is not used because it hides the flags and the point matching.

Copy-stand geometry is the main risk to this fit. A set of views that are all
parallel to the sensor and at one distance cannot separate focal length from
object distance well, and constrains the distortion terms only over the region
the board happens to cover. :func:`pose_diagnostics` and :func:`coverage`
measure both conditions so the report can say whether the capture set actually
supports the numbers.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .detect import Detection
from .geometry import BoardSpec

logger = logging.getLogger(__name__)

#: Order of the standard-deviation vector returned by calibrateCameraExtended.
INTRINSIC_NAMES: tuple[str, ...] = (
    "fx",
    "fy",
    "cx",
    "cy",
    "k1",
    "k2",
    "p1",
    "p2",
    "k3",
    "k4",
    "k5",
    "k6",
    "s1",
    "s2",
    "s3",
    "s4",
    "taux",
    "tauy",
)

DEFAULT_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)


class CalibrationError(RuntimeError):
    """Raised when a calibration cannot be attempted or has failed."""


@dataclass(frozen=True)
class DistortionModel:
    """Which distortion terms are free."""

    radial_terms: int = 2  # 2 -> k1,k2 (k3 fixed at 0); 3 -> k1,k2,k3
    tangential: bool = True
    rational: bool = False  # k1..k6
    fix_principal_point: bool = False
    fix_aspect_ratio: bool = False
    fix_focal_length: bool = False  # hold fx, fy at the seeded values (degenerate fallback)

    def flags(self) -> int:
        if self.rational and self.radial_terms != 3:
            raise CalibrationError("the rational model requires radial_terms=3")
        flags = 0
        if self.rational:
            flags |= cv2.CALIB_RATIONAL_MODEL
        elif self.radial_terms == 2:
            flags |= cv2.CALIB_FIX_K3
        elif self.radial_terms != 3:
            raise CalibrationError(f"radial_terms must be 2 or 3; got {self.radial_terms}")
        if not self.tangential:
            flags |= cv2.CALIB_ZERO_TANGENT_DIST
        if self.fix_principal_point:
            flags |= cv2.CALIB_FIX_PRINCIPAL_POINT
        if self.fix_aspect_ratio:
            flags |= cv2.CALIB_FIX_ASPECT_RATIO
        if self.fix_focal_length:
            flags |= cv2.CALIB_FIX_FOCAL_LENGTH
        return flags

    def free_names(self) -> tuple[str, ...]:
        names: list[str] = []
        if not self.fix_focal_length:
            names += ["fx", "fy"]
        if not self.fix_principal_point:
            names += ["cx", "cy"]
        names += ["k1", "k2"]
        if self.tangential:
            names += ["p1", "p2"]
        if self.radial_terms == 3 or self.rational:
            names.append("k3")
        if self.rational:
            names += ["k4", "k5", "k6"]
        return tuple(names)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": "opencv_rational" if self.rational else "opencv_brown_conrady",
            "radial_terms": 6 if self.rational else self.radial_terms,
            "tangential": self.tangential,
            "fix_principal_point": self.fix_principal_point,
            "fix_aspect_ratio": self.fix_aspect_ratio,
            "fix_focal_length": self.fix_focal_length,
            "free_parameters": list(self.free_names()),
        }


@dataclass
class Calibration:
    """Result of one calibration fit."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_size: tuple[int, int]
    rms: float
    per_view_rms: np.ndarray
    std_intrinsics: np.ndarray
    rvecs: list[np.ndarray]
    tvecs: list[np.ndarray]
    detections: list[Detection]
    model: DistortionModel
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])

    def std_of(self, name: str) -> float | None:
        """Standard deviation of an intrinsic parameter, if it was free."""
        if name not in INTRINSIC_NAMES:
            return None
        index = INTRINSIC_NAMES.index(name)
        values = np.asarray(self.std_intrinsics).reshape(-1)
        if index >= values.size:
            return None
        value = float(values[index])
        return value if np.isfinite(value) and value > 0 else None


def match_points(
    detection: Detection, board: cv2.aruco.CharucoBoard, spec: BoardSpec | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Object (mm) and image (px) points for one detection.

    With ``spec``, its two-axis print scale (``y_over_x``) is applied to the object
    points (gross_neuropathology change).
    """
    object_points, image_points = board.matchImagePoints(  # type: ignore[call-overload]
        detection.corners, detection.ids
    )
    if object_points is None or image_points is None:
        raise CalibrationError(f"{detection.path.name}: matchImagePoints returned nothing")
    obj = np.asarray(object_points, dtype=np.float32).reshape(-1, 1, 3)
    if spec is not None:
        obj = spec.scale_object_points(obj)
    return obj, np.asarray(image_points, dtype=np.float32).reshape(-1, 1, 2)


def initial_camera_matrix(
    image_size: tuple[int, int],
    focal_length_mm: float,
    sensor_width_mm: float,
) -> np.ndarray:
    """Seed matrix from the EXIF focal length and a known sensor width."""
    if sensor_width_mm <= 0 or focal_length_mm <= 0:
        raise CalibrationError("focal length and sensor width must be positive")
    width, height = image_size
    fx = focal_length_mm * width / sensor_width_mm
    return np.array(
        [[fx, 0.0, (width - 1) / 2.0], [0.0, fx, (height - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def calibrate(
    detections: Sequence[Detection],
    spec: BoardSpec,
    *,
    model: DistortionModel | None = None,
    initial_matrix: np.ndarray | None = None,
    criteria: tuple[int, int, float] = DEFAULT_CRITERIA,
) -> Calibration:
    """Fit intrinsics and distortion to a set of detections."""
    detections = list(detections)
    if len(detections) < 3:
        raise CalibrationError(f"need at least 3 views to calibrate; got {len(detections)}")
    sizes = {d.image_size for d in detections}
    if len(sizes) != 1:
        detail = ", ".join(f"{d.path.name}={d.image_size}" for d in detections)
        raise CalibrationError(f"all views must share one image size; got {detail}")
    image_size = detections[0].image_size

    board = spec.build()
    object_points, image_points = [], []
    for detection in detections:
        obj, img = match_points(detection, board, spec)
        if obj.shape[0] < 6:
            raise CalibrationError(f"{detection.path.name}: only {obj.shape[0]} matched points")
        object_points.append(obj)
        image_points.append(img)

    model = model or DistortionModel()
    if model.fix_focal_length and initial_matrix is None:
        raise CalibrationError(
            "fix_focal_length needs an initial camera matrix to fix fx, fy to "
            "(seed it from EXIF with --sensor-width-mm)"
        )
    flags = model.flags()
    init_matrix: np.ndarray | None = None
    init_dist: np.ndarray | None = None
    if initial_matrix is not None:
        init_matrix = np.asarray(initial_matrix, dtype=np.float64).copy()
        init_dist = np.zeros((5, 1), dtype=np.float64)
        flags |= cv2.CALIB_USE_INTRINSIC_GUESS
    elif model.fix_aspect_ratio:
        # CALIB_FIX_ASPECT_RATIO holds fy/fx at the value in the input matrix.
        init_matrix = np.eye(3, dtype=np.float64)
        init_dist = np.zeros((5, 1), dtype=np.float64)

    (
        rms,
        camera_matrix,
        dist_coeffs,
        rvecs,
        tvecs,
        std_intrinsics,
        _std_extrinsics,
        per_view,
    ) = cv2.calibrateCameraExtended(
        object_points,
        image_points,
        image_size,
        init_matrix,  # type: ignore[arg-type]  # cv2 accepts None to disable the guess
        init_dist,  # type: ignore[arg-type]
        flags=flags,
        criteria=criteria,
    )
    if not np.isfinite(rms):
        raise CalibrationError("calibration did not converge (non-finite RMS)")

    return Calibration(
        camera_matrix=np.asarray(camera_matrix, dtype=np.float64),
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64).reshape(-1),
        image_size=image_size,
        rms=float(rms),
        per_view_rms=np.asarray(per_view, dtype=np.float64).reshape(-1),
        std_intrinsics=np.asarray(std_intrinsics, dtype=np.float64).reshape(-1),
        rvecs=[np.asarray(r, dtype=np.float64).reshape(3, 1) for r in rvecs],
        tvecs=[np.asarray(t, dtype=np.float64).reshape(3, 1) for t in tvecs],
        detections=detections,
        model=model,
    )


def corner_residuals(calibration: Calibration, spec: BoardSpec) -> list[np.ndarray]:
    """Per-corner reprojection error magnitude (px) for each view."""
    board = spec.build()
    residuals = []
    for detection, rvec, tvec in zip(
        calibration.detections, calibration.rvecs, calibration.tvecs, strict=True
    ):
        obj, img = match_points(detection, board, spec)
        projected, _ = cv2.projectPoints(
            obj, rvec, tvec, calibration.camera_matrix, calibration.dist_coeffs
        )
        delta = projected.reshape(-1, 2) - img.reshape(-1, 2)
        residuals.append(np.linalg.norm(delta, axis=1))
    return residuals


def drop_corner_outliers(
    calibration: Calibration,
    spec: BoardSpec,
    *,
    sigma: float = 4.0,
    floor_px: float = 0.5,
    min_corners: int = 12,
) -> tuple[list[Detection], dict[str, Any]]:
    """Remove individual corners whose residual is a robust outlier.

    A single mis-localised corner (a scratch, a specular highlight, a shadow at
    a paper crease) can dominate the fit. The threshold is median + sigma*MAD,
    with a floor so that an already-excellent fit is not pruned to nothing.
    """
    residuals = corner_residuals(calibration, spec)
    stacked = np.concatenate(residuals)
    median = float(np.median(stacked))
    mad = float(np.median(np.abs(stacked - median)))
    threshold = max(median + sigma * 1.4826 * mad, floor_px)

    kept: list[Detection] = []
    removed = 0
    per_view: list[dict[str, Any]] = []
    for detection, residual in zip(calibration.detections, residuals, strict=True):
        mask = residual <= threshold
        if int(mask.sum()) < min_corners:
            mask = np.ones_like(mask)  # keep the view intact rather than cripple it
        removed += int((~mask).sum())
        per_view.append({"file": detection.path.name, "corners_dropped": int((~mask).sum())})
        kept.append(
            Detection(
                path=detection.path,
                image_size=detection.image_size,
                corners=detection.corners[mask],
                ids=detection.ids[mask],
                n_markers=detection.n_markers,
            )
        )
    info = {
        "threshold_px": threshold,
        "residual_median_px": median,
        "residual_mad_px": mad,
        "corners_removed": removed,
        "per_view": per_view,
    }
    return kept, info


def pose_diagnostics(calibration: Calibration) -> dict[str, Any]:
    """Board tilt, in-plane rotation and distance for each view.

    ``tilt_deg`` is the angle between the board normal and the optical axis:
    0 deg is exactly fronto-parallel. A set with no tilt variation leaves the
    focal length and the object distance correlated.
    """
    views = []
    for detection, rvec, tvec in zip(
        calibration.detections, calibration.rvecs, calibration.tvecs, strict=True
    ):
        rotation, _ = cv2.Rodrigues(rvec)
        cos_tilt = min(1.0, abs(float(rotation[2, 2])))
        views.append(
            {
                "file": detection.path.name,
                "tilt_deg": float(np.degrees(np.arccos(cos_tilt))),
                "in_plane_rotation_deg": float(
                    np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
                ),
                "distance_mm": float(np.linalg.norm(tvec)),
            }
        )
    tilts = np.array([v["tilt_deg"] for v in views])
    rolls = np.array([v["in_plane_rotation_deg"] for v in views])
    distances = np.array([v["distance_mm"] for v in views])
    return {
        "views": views,
        "tilt_deg_min": float(tilts.min()),
        "tilt_deg_max": float(tilts.max()),
        "in_plane_rotation_deg_range": float(rolls.max() - rolls.min()),
        "distance_mm_mean": float(distances.mean()),
        "distance_mm_range": float(distances.max() - distances.min()),
    }


def coverage(
    detections: Sequence[Detection], image_size: tuple[int, int], grid: int = 6
) -> dict[str, Any]:
    """Fraction of image cells that contain at least one detected corner."""
    width, height = image_size
    occupied = np.zeros((grid, grid), dtype=bool)
    for detection in detections:
        points = detection.points
        col = np.clip((points[:, 0] / width * grid).astype(int), 0, grid - 1)
        row = np.clip((points[:, 1] / height * grid).astype(int), 0, grid - 1)
        occupied[row, col] = True
    return {
        "grid": grid,
        "cells_occupied": int(occupied.sum()),
        "cells_total": grid * grid,
        "fraction": float(occupied.mean()),
        "map": occupied.astype(int).tolist(),
    }


def distortion_profile(calibration: Calibration, samples: int = 5) -> dict[str, Any]:
    """How far undistortion actually moves pixels, as a function of radius.

    Reported as the displacement between a distorted pixel and its undistorted
    position, along the image diagonal from the principal point outwards.
    """
    width, height = calibration.image_size
    cx, cy = calibration.cx, calibration.cy
    corner = np.array([width - 1.0, height - 1.0])
    direction = corner - np.array([cx, cy])
    fractions = np.linspace(1.0 / samples, 1.0, samples)
    points = np.array(
        [[cx + f * direction[0], cy + f * direction[1]] for f in fractions],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    undistorted = cv2.undistortPoints(
        points,
        calibration.camera_matrix,
        calibration.dist_coeffs,
        P=calibration.camera_matrix,
    ).reshape(-1, 2)
    displacement = np.linalg.norm(undistorted - points.reshape(-1, 2), axis=1)
    radius = np.linalg.norm(points.reshape(-1, 2) - np.array([cx, cy]), axis=1)
    return {
        "radius_px": radius.tolist(),
        "displacement_px": displacement.tolist(),
        "max_displacement_px": float(np.max(displacement)),
    }


def leave_one_out(
    detections: Sequence[Detection],
    spec: BoardSpec,
    *,
    model: DistortionModel | None = None,
    initial_matrix: np.ndarray | None = None,
) -> dict[str, Any]:
    """Hold out each view, refit, and reproject the held-out view.

    Reprojection RMS on the fitted views is an in-sample statistic and falls as
    parameters are added. This refits without each view and then solves only
    that view's pose with the held-out intrinsics, so the resulting error
    reflects how well the intrinsics generalise. A large gap between the
    in-sample RMS and the held-out RMS indicates too few or too similar views
    for the number of free parameters.
    """
    detections = list(detections)
    if len(detections) < 4:
        raise CalibrationError("leave-one-out needs at least 4 views")
    board = spec.build()
    per_view: list[dict[str, Any]] = []
    for index, held_out in enumerate(detections):
        subset = detections[:index] + detections[index + 1 :]
        fit = calibrate(subset, spec, model=model, initial_matrix=initial_matrix)
        obj, img = match_points(held_out, board, spec)
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, fit.camera_matrix, fit.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            per_view.append({"file": held_out.path.name, "holdout_rms_px": None})
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, fit.camera_matrix, fit.dist_coeffs, rvec, tvec)
        projected, _ = cv2.projectPoints(obj, rvec, tvec, fit.camera_matrix, fit.dist_coeffs)
        error = np.linalg.norm(projected.reshape(-1, 2) - img.reshape(-1, 2), axis=1)
        per_view.append(
            {
                "file": held_out.path.name,
                "holdout_rms_px": float(np.sqrt(np.mean(error**2))),
                "holdout_max_px": float(error.max()),
                "fx_without_view": fit.fx,
                "cx_without_view": fit.cx,
                "cy_without_view": fit.cy,
            }
        )
    values = [v["holdout_rms_px"] for v in per_view if v["holdout_rms_px"] is not None]
    fx_values = [v["fx_without_view"] for v in per_view if "fx_without_view" in v]
    return {
        "per_view": per_view,
        "holdout_rms_px_mean": float(np.mean(values)) if values else None,
        "holdout_rms_px_max": float(np.max(values)) if values else None,
        "fx_spread_px": float(np.max(fx_values) - np.min(fx_values)) if fx_values else None,
    }
