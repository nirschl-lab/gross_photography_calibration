# Provenance: nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/selfcheck.py. Local changes: UPSTREAM.md.
"""Synthetic ground-truth self-check of the calibration (``gpcal selfcheck``).

Ported from ``autoradiography_image/scripts/charuco_selfcheck.py``. Views of the
ChArUco board are rendered from a camera with known intrinsics and distortion, under
three capture plans (ARG design notes §2.2):

- **C**, tilted board: the camera must be recovered and the geometry gate must pass
- **A**, translation only, and **B**, in-plane roll only: degenerate; the gate must fail
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from charuco_calib.calibrate import (
    DistortionModel,
    calibrate,
    coverage,
    distortion_profile,
    leave_one_out,
    pose_diagnostics,
)
from charuco_calib.detect import Detection, detect, make_detector
from charuco_calib.geometry import BoardSpec
from charuco_calib.geometry_gate import evaluate_geometry
from charuco_calib.synth import POSE_SETS, RenderedBoard, render_board, synthesize_view

TRUE_DISTORTION = np.array([-0.020, 0.008, 4.0e-4, -2.0e-4, 0.0])


def true_camera(width: int = 924, height: int = 616, focal_mm: float = 60.0) -> np.ndarray:
    """A D850-like 60 mm camera scaled to a small frame, principal point off centre."""
    focal = focal_mm * width / 35.9
    return np.array(
        [
            [focal, 0.0, (width - 1) / 2.0 + 5.0],
            [0.0, focal, (height - 1) / 2.0 - 4.0],
            [0.0, 0.0, 1.0],
        ]
    )


def map_agreement(
    true_matrix: np.ndarray,
    true_dist: np.ndarray,
    fit_matrix: np.ndarray,
    fit_dist: np.ndarray,
    size: tuple[int, int],
    step: int = 25,
) -> dict[str, float]:
    """RMS and max difference of the two undistortion maps over the frame (px)."""
    width, height = size
    gx, gy = np.meshgrid(
        np.arange(0, width, step, dtype=np.float64), np.arange(0, height, step, dtype=np.float64)
    )
    points = np.stack([gx, gy], axis=-1).reshape(-1, 1, 2)
    a = cv2.undistortPoints(points, true_matrix, true_dist, P=true_matrix)
    b = cv2.undistortPoints(points, fit_matrix, fit_dist, P=fit_matrix)
    delta = np.linalg.norm(a.reshape(-1, 2) - b.reshape(-1, 2), axis=1)
    return {"rms_px": float(np.sqrt(np.mean(delta**2))), "max_px": float(delta.max())}


def render_for(spec: BoardSpec, width: int, supersample: int) -> RenderedBoard:
    px_per_mm = 1.15 * supersample * width / spec.board_width_mm
    return render_board(spec, px_per_mm=px_per_mm, margin_mm=spec.square_mm)


def synthetic_views(
    condition: str,
    spec: BoardSpec,
    render: RenderedBoard,
    true_matrix: np.ndarray,
    true_dist: np.ndarray,
    size: tuple[int, int],
    *,
    supersample: int = 2,
    noise_sd: float = 0.0,
    seed: int = 0,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    views = []
    for rvec, tvec in POSE_SETS[condition](spec, true_matrix, size):
        view = synthesize_view(
            render, true_matrix, true_dist, rvec, tvec, size, supersample=supersample
        )
        if noise_sd > 0:
            view = np.clip(view + rng.normal(0.0, noise_sd, view.shape), 0, 255).astype(np.uint8)
        views.append(view)
    return views


def run_condition(
    condition: str,
    spec: BoardSpec,
    render: RenderedBoard,
    true_matrix: np.ndarray,
    true_dist: np.ndarray,
    size: tuple[int, int],
    *,
    supersample: int = 2,
    noise_sd: float = 0.0,
    detect_spec: BoardSpec | None = None,
) -> dict[str, Any]:
    """Render, detect, calibrate and gate one capture plan; compare with the truth.

    ``detect_spec`` is the board the pipeline believes in (default ``spec``); passing a
    different one models a wrong print-scale assumption.
    """
    fit_spec = detect_spec or spec
    detections: list[Detection] = []
    for index, view in enumerate(
        synthetic_views(
            condition,
            spec,
            render,
            true_matrix,
            true_dist,
            size,
            supersample=supersample,
            noise_sd=noise_sd,
        )
    ):
        det = detect(view, make_detector(fit_spec, size), Path(f"synthetic_{index:02d}.png"))
        if det is not None:
            detections.append(det)
    if len(detections) < 6:
        return {"condition": condition, "error": f"only {len(detections)} views detected"}
    model = DistortionModel(radial_terms=2)
    result = calibrate(detections, fit_spec, model=model)
    holdout = leave_one_out(detections, fit_spec, model=model)
    pose = pose_diagnostics(result)
    gate = evaluate_geometry(pose, holdout, fx_reference=result.fx)
    focal = float(true_matrix[0, 0])
    return {
        "condition": condition,
        "views_detected": len(detections),
        "recovered": {
            "fx": result.fx,
            "fy": result.fy,
            "cx": result.cx,
            "cy": result.cy,
            "distortion": result.dist_coeffs.tolist(),
        },
        "rms_reprojection_px": result.rms,
        "holdout_rms_px_mean": holdout.get("holdout_rms_px_mean"),
        "focal_relative_error": abs(result.fx - focal) / focal,
        "principal_point_error_px": float(
            np.hypot(result.cx - true_matrix[0, 2], result.cy - true_matrix[1, 2])
        ),
        "undistortion_map_agreement_px": map_agreement(
            true_matrix, true_dist, result.camera_matrix, result.dist_coeffs, size
        ),
        "distance_mm_mean": pose["distance_mm_mean"],
        "tilt_range_deg": [pose["tilt_deg_min"], pose["tilt_deg_max"]],
        "coverage_fraction": coverage(detections, size)["fraction"],
        "max_distortion_px": distortion_profile(result)["max_displacement_px"],
        "geometry_gate": gate.to_dict(),
    }


def run_selfcheck(
    spec: BoardSpec, *, width: int = 924, height: int = 616, supersample: int = 2
) -> dict[str, Any]:
    """Run plans C, A and B on ``spec`` and judge them: C must recover the true camera
    and pass the geometry gate; A and B must be rejected as degenerate."""
    size = (width, height)
    k, d = true_camera(*size), TRUE_DISTORTION.copy()
    render = render_for(spec, width, supersample)
    conditions = {
        cond: run_condition(cond, spec, render, k, d, size, supersample=supersample)
        for cond in ("C", "A", "B")
    }
    c = conditions["C"]
    ok_c = "error" not in c
    checks = {
        "C_detected": ok_c,
        "C_fx_within_0.5pct": ok_c and c["focal_relative_error"] <= 5e-3,
        "C_principal_point_within_5px": ok_c and c["principal_point_error_px"] <= 5.0,
        "C_undistortion_map_rms_within_0.5px": ok_c
        and c["undistortion_map_agreement_px"]["rms_px"] <= 0.5,
        "C_geometry_gate_passes": ok_c and bool(c["geometry_gate"]["passed"]),
        "A_geometry_gate_rejects": "error" not in conditions["A"]
        and not conditions["A"]["geometry_gate"]["passed"],
        "B_geometry_gate_rejects": "error" not in conditions["B"]
        and not conditions["B"]["geometry_gate"]["passed"],
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "image_size": list(size),
        "true_camera": {"camera_matrix": k.tolist(), "distortion": d.tolist()},
        "conditions": conditions,
    }
