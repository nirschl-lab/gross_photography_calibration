# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/report.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/report.py. Local changes: UPSTREAM.md.
"""Assembly of the calibration record and its human-readable summary.

The thresholds below are advisory. They are reported, never enforced: a capture
set can be unusual for a good reason, and silently dropping data is worse than
saying plainly that a number is weakly supported.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .calibrate import INTRINSIC_NAMES, Calibration
from .exifio import CaptureMetadata
from .geometry import BoardSpec, PrintScale
from .geometry_gate import GeometryGate

SCHEMA_ID = "charuco_calib/calibration/3"

#: Advisory thresholds used to raise warnings in the report.
THRESHOLDS = {
    "min_views": 8,
    "rms_px": 1.0,
    "holdout_ratio": 1.5,
    "tilt_range_deg": 5.0,
    "coverage_fraction": 0.60,
    "principal_point_offset_fraction": 0.05,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _significance(calibration: Calibration) -> list[dict[str, Any]]:
    """Value, standard deviation and |value|/sd for each free parameter."""
    rows = []
    free = set(calibration.model.free_names())
    values = {
        "fx": calibration.fx,
        "fy": calibration.fy,
        "cx": calibration.cx,
        "cy": calibration.cy,
    }
    coefficients = np.asarray(calibration.dist_coeffs).reshape(-1)
    for index, name in enumerate(("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")):
        if index < coefficients.size:
            values[name] = float(coefficients[index])
    for name in INTRINSIC_NAMES:
        if name not in values or name not in free:
            continue
        sd = calibration.std_of(name)
        rows.append(
            {
                "parameter": name,
                "value": values[name],
                "sd": sd,
                "abs_ratio": None if not sd else abs(values[name]) / sd,
            }
        )
    return rows


def build_report(
    calibration: Calibration,
    spec: BoardSpec,
    print_scale: PrintScale,
    *,
    board_json: Path,
    image_frame: str,
    detection_summaries: list[dict[str, Any]],
    metadata: list[CaptureMetadata],
    pose: dict[str, Any],
    coverage_info: dict[str, Any],
    distortion: dict[str, Any],
    holdout: dict[str, Any] | None,
    rejected: list[dict[str, Any]],
    corner_pruning: dict[str, Any] | None,
    command: list[str],
    geometry_gate: GeometryGate | None = None,
    per_image_sha256: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the JSON record written next to the undistorted images."""
    width, height = calibration.image_size
    optics = sorted({m.optics_key for m in metadata})
    warnings = _warnings(
        calibration, pose, coverage_info, holdout, optics, len(calibration.detections)
    )
    gates = _gates(calibration, pose, coverage_info, holdout, optics, geometry_gate)
    units_valid = geometry_gate is None or not geometry_gate.units_invalid
    return {
        "schema": SCHEMA_ID,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": command,
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "image_frame": image_frame,
        "camera": {
            "model": calibration.model.to_dict(),
            "camera_matrix": calibration.camera_matrix.tolist(),
            "distortion_coefficients": calibration.dist_coeffs.tolist(),
            "image_size": [width, height],
            "rms_reprojection_error_px": calibration.rms,
            "parameter_significance": _significance(calibration),
            "principal_point_offset_px": [
                calibration.cx - (width - 1) / 2.0,
                calibration.cy - (height - 1) / 2.0,
            ],
            "fy_over_fx": calibration.fy / calibration.fx,
        },
        "board": {
            "source_json": Path(board_json).name,
            "source_json_sha256": sha256(board_json),
            "print_scale": print_scale.to_dict(),
            "printed_geometry": spec.to_dict(),
            "scale_note": (
                "Intrinsics and distortion coefficients do not depend on the print "
                "scale. The scale sets the units of the extrinsics and of any "
                "derived millimetre measurement."
            ),
        },
        "capture": {
            "n_views_used": len(calibration.detections),
            "images_used": [d.path.name for d in calibration.detections],
            "images_rejected": rejected,
            "optics_configurations": [list(key) for key in optics],
            "per_image_sha256": per_image_sha256 or {},
            "metadata": [m.to_dict() for m in metadata],
        },
        "scale": {
            "units_valid": units_valid,
            "note": (
                "units_valid is false when the geometry gate was overridden with "
                "--allow-degenerate-geometry: the extrinsics and any millimetre "
                "measurement derived from them are not trustworthy, though the "
                "undistortion map remains usable."
            ),
        },
        "diagnostics": {
            "per_view": [
                {**summary, "reprojection_rms_px": float(rms)}
                for summary, rms in zip(detection_summaries, calibration.per_view_rms, strict=True)
            ],
            "pose": pose,
            "geometry_gate": geometry_gate.to_dict() if geometry_gate else None,
            "coverage": coverage_info,
            "distortion_profile": distortion,
            "corner_pruning": corner_pruning,
            "leave_one_out": holdout,
        },
        "gates": gates,
        "warnings": warnings,
    }


def _gates(
    calibration: Calibration,
    pose: dict[str, Any],
    coverage_info: dict[str, Any],
    holdout: dict[str, Any] | None,
    optics: list[Any],
    geometry_gate: GeometryGate | None,
) -> list[dict[str, Any]]:
    """Structured gate list so downstream code can assert on it."""
    rows: list[dict[str, Any]] = []
    if geometry_gate is not None:
        rows.extend(geometry_gate.to_dict()["checks"])

    n_views = len(calibration.detections)
    rows.append(
        {
            "id": "G-01",
            "level": "hard",
            "passed": n_views >= THRESHOLDS["min_views"],
            "observed": n_views,
            "threshold": THRESHOLDS["min_views"],
            "message": f"{n_views} views used (>= {THRESHOLDS['min_views']} expected)",
        }
    )
    rows.append(
        {
            "id": "G-04",
            "level": "soft",
            "passed": calibration.rms <= THRESHOLDS["rms_px"],
            "observed": round(calibration.rms, 4),
            "threshold": THRESHOLDS["rms_px"],
            "message": f"in-sample reprojection RMS {calibration.rms:.4f} px",
        }
    )
    if holdout and holdout.get("holdout_rms_px_mean"):
        ratio = holdout["holdout_rms_px_mean"] / max(calibration.rms, 1e-9)
        rows.append(
            {
                "id": "G-05",
                "level": "soft",
                "passed": ratio <= THRESHOLDS["holdout_ratio"],
                "observed": round(ratio, 3),
                "threshold": THRESHOLDS["holdout_ratio"],
                "message": f"held-out RMS is {ratio:.2f}x the in-sample RMS",
            }
        )
    rows.append(
        {
            "id": "G-06",
            "level": "soft",
            "passed": coverage_info["fraction"] >= THRESHOLDS["coverage_fraction"],
            "observed": round(coverage_info["fraction"], 3),
            "threshold": THRESHOLDS["coverage_fraction"],
            "message": f"detected corners cover {coverage_info['fraction']:.0%} of the frame",
        }
    )
    rows.append(
        {
            "id": "G-10",
            "level": "hard",
            "passed": len(optics) == 1,
            "observed": len(optics),
            "threshold": 1,
            "message": f"{len(optics)} distinct optical configuration(s) in the set",
        }
    )
    return rows


def _warnings(
    calibration: Calibration,
    pose: dict[str, Any],
    coverage_info: dict[str, Any],
    holdout: dict[str, Any] | None,
    optics: list[Any],
    n_views: int,
) -> list[str]:
    messages: list[str] = []
    if n_views < THRESHOLDS["min_views"]:
        messages.append(
            f"only {n_views} views were used; {THRESHOLDS['min_views']} or more is "
            "usual for a stable fit"
        )
    if calibration.rms > THRESHOLDS["rms_px"]:
        messages.append(
            f"in-sample RMS reprojection error {calibration.rms:.3f} px exceeds "
            f"{THRESHOLDS['rms_px']} px; check focus, motion blur and board flatness"
        )
    tilt_range = pose["tilt_deg_max"] - pose["tilt_deg_min"]
    if tilt_range < THRESHOLDS["tilt_range_deg"]:
        messages.append(
            f"board tilt varies by only {tilt_range:.1f} deg across views; focal "
            "length and object distance are poorly separated without tilted views"
        )
    if coverage_info["fraction"] < THRESHOLDS["coverage_fraction"]:
        messages.append(
            f"detected corners cover {coverage_info['fraction']:.0%} of the frame; "
            "distortion at the unsampled edges is extrapolated"
        )
    if holdout and holdout.get("holdout_rms_px_mean"):
        ratio = holdout["holdout_rms_px_mean"] / max(calibration.rms, 1e-9)
        if ratio > THRESHOLDS["holdout_ratio"]:
            messages.append(
                f"held-out RMS is {ratio:.1f}x the in-sample RMS; the model has more "
                "free parameters than these views support"
            )
    width, height = calibration.image_size
    offset = max(
        abs(calibration.cx - (width - 1) / 2.0) / width,
        abs(calibration.cy - (height - 1) / 2.0) / height,
    )
    if offset > THRESHOLDS["principal_point_offset_fraction"]:
        messages.append(
            f"principal point sits {offset:.1%} of the frame from the image centre, "
            "which is large for a well-mounted lens"
        )
    sd_fx = calibration.std_of("fx")
    sd_fy = calibration.std_of("fy")
    if sd_fx and sd_fy:
        difference = abs(calibration.fy - calibration.fx)
        combined = float(np.hypot(sd_fx, sd_fy))
        if combined > 0 and difference / combined > 3.0:
            messages.append(
                f"fx and fy differ by {difference:.1f} px, more than 3 combined "
                "standard deviations; pixels are expected to be square"
            )
    for row in _significance(calibration):
        if (
            row["parameter"].startswith(("k", "p"))
            and row["abs_ratio"] is not None
            and row["abs_ratio"] < 2.0
        ):
            messages.append(
                f"{row['parameter']} = {row['value']:.5g} is within 2 standard "
                "deviations of zero; consider dropping it from the model"
            )
    if len(optics) > 1:
        messages.append(
            f"{len(optics)} distinct body/lens/focal-length/aperture configurations "
            "in this set; a calibration applies to one configuration"
        )
    return messages


def format_summary(report: dict[str, Any]) -> str:
    """Compact console summary of a calibration report."""
    camera = report["camera"]
    matrix = np.asarray(camera["camera_matrix"])
    width, height = camera["image_size"]
    free = ", ".join(camera["model"]["free_parameters"])
    offset = camera["principal_point_offset_px"]
    distortion = ", ".join(f"{v:.6g}" for v in camera["distortion_coefficients"])
    lines = [
        f"frame            {report['image_frame']} ({width} x {height} px)",
        f"views used       {report['capture']['n_views_used']}",
        f"model            {camera['model']['family']}, free: {free}",
        f"fx, fy           {matrix[0][0]:.2f}, {matrix[1][1]:.2f} px",
        (
            f"cx, cy           {matrix[0][2]:.2f}, {matrix[1][2]:.2f} px "
            f"(offset {offset[0]:+.1f}, {offset[1]:+.1f})"
        ),
        f"distortion       {distortion}",
        f"RMS reprojection {camera['rms_reprojection_error_px']:.4f} px",
    ]
    holdout = report["diagnostics"].get("leave_one_out")
    if holdout and holdout.get("holdout_rms_px_mean") is not None:
        lines.append(
            f"held-out RMS     {holdout['holdout_rms_px_mean']:.4f} px mean, "
            f"{holdout['holdout_rms_px_max']:.4f} px max"
        )
    pose = report["diagnostics"]["pose"]
    lines.append(f"board tilt       {pose['tilt_deg_min']:.1f} to {pose['tilt_deg_max']:.1f} deg")
    lines.append(
        f"distance         {pose['distance_mm_mean']:.1f} mm mean "
        f"(range {pose['distance_mm_range']:.1f} mm, print scale "
        f"{report['board']['print_scale']['method']})"
    )
    coverage_info = report["diagnostics"]["coverage"]
    lines.append(
        f"frame coverage   {coverage_info['cells_occupied']}/{coverage_info['cells_total']} "
        f"cells ({coverage_info['fraction']:.0%})"
    )
    lines.append(
        f"max undistortion {report['diagnostics']['distortion_profile']['max_displacement_px']:.2f} px "
        "at the frame corner"
    )
    gate = report["diagnostics"].get("geometry_gate")
    if gate is not None:
        if gate["geometry_degenerate"] and gate["overridden"]:
            state = "DEGENERATE (overridden; extrinsics units_invalid)"
        elif gate["geometry_degenerate"]:
            state = "FAILED (capture geometry is degenerate)"
        else:
            state = "passed"
        lines.append(f"geometry gate    {state}")
        for check in gate["checks"]:
            if not check["passed"]:
                lines.append(f"  - {check['id']}: {check['message']}")
    failed_hard = [
        g
        for g in report.get("gates", [])
        if g["level"] == "hard"
        and not g["passed"]
        and not str(g["id"]).startswith("G-02")
        and g["id"] != "G-03"
    ]
    for g in failed_hard:
        lines.append(f"gate {g['id']} FAILED  {g['message']}")
    if report["warnings"]:
        lines.append("")
        lines.append("warnings:")
        lines += [f"  - {message}" for message in report["warnings"]]
    return "\n".join(lines)


def write_json(payload: dict[str, Any], path: Path) -> None:
    # Atomic, so --overwrite never leaves a truncated file.
    from ._io import atomic_write_text

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False) + "\n")
