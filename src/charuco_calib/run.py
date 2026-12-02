# Provenance: nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/run.py. Local changes: UPSTREAM.md.
"""``gpcal calibrate``: detect -> fit -> diagnose -> gates -> report.

Ported from ``autoradiography_image/scripts/02_charuco_calibrate.py`` by way of
``gross_neuropathology``. Behaviour:

- all frames must share one **source format** (raw or rgb) and one **optical
  configuration** (camera, serial, lens, focal length, aperture); a calibration applies
  only to photos taken and processed the same way
- the print scale can be measured on **both axes**; a print whose axes differ by more
  than 0.2 % is refused (exit 2) and must be reprinted
- **acceptance gates** G-07 (in-sample RMS) and G-08 (mean held-out RMS from
  leave-one-out) are hard; their thresholds can be changed per run and are recorded
- camera settings are **recorded and summarized, never enforced**

Exit codes: 0 ok, 2 invalid input, 3 quality gate failed, 4 degenerate capture geometry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .calibrate import (
    CalibrationError,
    DistortionModel,
    calibrate,
    coverage,
    distortion_profile,
    drop_corner_outliers,
    initial_camera_matrix,
    leave_one_out,
    pose_diagnostics,
)
from .capture_setup import CaptureSetup, resolve_setup, settings_summary
from .detect import detection_summary
from .exifio import SENSOR_WIDTH_MM
from .geometry import BoardSpec, PrintScale
from .geometry_gate import evaluate_geometry
from .images import Frame, list_images, source_format
from .pipeline import FrameReadError, detect_directory, overlay_name
from .report import build_report, sha256

logger = logging.getLogger(__name__)

DEFAULT_MAX_RMS_PX = 0.5
DEFAULT_MAX_HOLDOUT_RMS_PX = 0.6
EXIT_OK, EXIT_INPUT, EXIT_QUALITY, EXIT_DEGENERATE = 0, 2, 3, 4


@dataclass
class CalibOptions:
    frame: Frame = "sensor"
    min_corners: int = 20
    radial: int = 2
    rational: bool = False
    tangential: bool = True
    fix_principal_point: bool = False
    fix_aspect_ratio: bool = False
    fix_focal_length: bool = False
    sensor_width_mm: float | None = None
    prune_corners: bool = False
    prune_sigma: float = 4.0
    allow_degenerate_geometry: bool = False
    max_rms_px: float = DEFAULT_MAX_RMS_PX
    max_holdout_rms_px: float = DEFAULT_MAX_HOLDOUT_RMS_PX
    workers: int = 1
    diagnostics_dir: Path | None = None
    overwrite: bool = False
    setup: CaptureSetup = field(default_factory=CaptureSetup)
    command: list[str] = field(default_factory=list)


@dataclass
class CalibOutcome:
    exit_code: int
    message: str
    report: dict[str, Any] | None = None


def run_calibration(
    photos: Path,
    board_json: Path,
    spec: BoardSpec,
    print_scale: PrintScale,
    opts: CalibOptions,
) -> CalibOutcome:
    if opts.allow_degenerate_geometry and not (opts.fix_focal_length or opts.fix_principal_point):
        return CalibOutcome(
            EXIT_INPUT,
            "--allow-degenerate-geometry needs --fix-focal-length and/or --fix-principal-point",
        )
    if print_scale.reprint:
        return CalibOutcome(
            EXIT_INPUT,
            f"the printed board's axes differ by {print_scale.detail['anisotropy']:.4f} "
            f"(limit {print_scale.detail['anisotropy_limit']}); reprint it at 100%",
        )
    try:
        paths = list_images(photos)
    except (FileNotFoundError, NotADirectoryError) as exc:
        return CalibOutcome(EXIT_INPUT, str(exc))
    formats = {source_format(p) for p in paths}
    if len(formats) != 1:
        return CalibOutcome(
            EXIT_INPUT,
            f"mixed raw and rgb frames {sorted(formats)}; calibrate each format separately",
        )
    fmt = formats.pop()

    if opts.diagnostics_dir is not None and not opts.overwrite:
        existing = [
            overlay_name(p) for p in paths if (opts.diagnostics_dir / overlay_name(p)).exists()
        ]
        if existing:
            return CalibOutcome(
                EXIT_INPUT,
                f"diagnostic overlays exist in {opts.diagnostics_dir} "
                f"({', '.join(existing[:3])}{' …' if len(existing) > 3 else ''}); "
                "use --overwrite or another --diagnostics-dir",
            )
    try:
        run = detect_directory(
            paths,
            spec,
            frame=opts.frame,
            min_corners=opts.min_corners,
            workers=opts.workers,
            diagnostics_dir=opts.diagnostics_dir,
        )
    except FrameReadError as exc:
        return CalibOutcome(EXIT_INPUT, f"a calibration frame cannot be read: {exc}")
    if len(run.detections) < 3:
        return CalibOutcome(
            EXIT_INPUT,
            f"only {len(run.detections)} usable views (need >= 3, ideally 12+). Check that "
            "--board names the board in the photos: the S, M and L boards use different "
            "marker ids, so the wrong board finds no corners",
        )

    # An upright-frame model is only valid for photos with the same EXIF orientation:
    # rotating the pixels does not rotate the principal point or tangential terms.
    orientations = {m.orientation for m in run.all_metadata}
    if opts.frame == "upright" and len(orientations) > 1:
        return CalibOutcome(
            EXIT_INPUT,
            f"the frames mix EXIF orientations {sorted(orientations)}; an upright-frame "
            "calibration needs one (or use the sensor frame)",
        )

    optics = {m.optics_key for m in run.all_metadata}
    if len(optics) > 1:
        return CalibOutcome(
            EXIT_INPUT,
            f"the frames mix {len(optics)} optical configurations (camera, serial, lens, "
            "focal length, aperture); calibrate each configuration separately",
        )

    initial = None
    focal = next((m.focal_length_mm for m in run.metadata if m.focal_length_mm), None)
    sensor = opts.sensor_width_mm or SENSOR_WIDTH_MM.get(run.metadata[0].model or "")
    if focal and sensor:
        # The sensor width is along the sensor's x axis. Upright frames with EXIF
        # orientation 5-8 are transposed, so seed fx from the sensor-frame width and put
        # the principal point at the centre of the transposed image.
        w, h = run.detections[0].image_size
        transposed = opts.frame == "upright" and run.metadata[0].orientation in (5, 6, 7, 8)
        initial = initial_camera_matrix((h, w) if transposed else (w, h), focal, sensor)
        initial[0, 2], initial[1, 2] = (w - 1) / 2.0, (h - 1) / 2.0
    if opts.fix_focal_length and initial is None:
        return CalibOutcome(
            EXIT_INPUT, "--fix-focal-length needs a focal length in EXIF and --sensor-width-mm"
        )

    model = DistortionModel(
        radial_terms=3 if opts.rational else opts.radial,
        tangential=opts.tangential,
        rational=opts.rational,
        fix_principal_point=opts.fix_principal_point,
        fix_aspect_ratio=opts.fix_aspect_ratio,
        fix_focal_length=opts.fix_focal_length,
    )
    try:
        result = calibrate(run.detections, spec, model=model, initial_matrix=initial)
        detections = run.detections
        pruning = None
        if opts.prune_corners:
            detections, pruning = drop_corner_outliers(result, spec, sigma=opts.prune_sigma)
            result = calibrate(detections, spec, model=model, initial_matrix=initial)
        holdout = (
            leave_one_out(detections, spec, model=model, initial_matrix=initial)
            if len(detections) >= 4
            else None
        )
    except CalibrationError as exc:
        return CalibOutcome(EXIT_INPUT, str(exc))

    pose = pose_diagnostics(result)
    gate = evaluate_geometry(
        pose,
        holdout,
        fx_reference=result.fx,
        allow_degenerate=opts.allow_degenerate_geometry,
        focal_or_pp_fixed=opts.fix_focal_length or opts.fix_principal_point,
    )
    used = {d.path for d in detections}
    report = build_report(
        result,
        spec,
        print_scale,
        board_json=board_json,
        image_frame=opts.frame,
        detection_summaries=[detection_summary(d, spec) for d in detections],
        metadata=[m for m in run.metadata if m.path in used],
        pose=pose,
        coverage_info=coverage(detections, result.image_size),
        distortion=distortion_profile(result),
        holdout=holdout,
        rejected=run.rejected,
        corner_pruning=pruning,
        command=opts.command,
        geometry_gate=gate,
        per_image_sha256={d.path.name: sha256(d.path) for d in detections},
    )
    holdout_mean = (holdout or {}).get("holdout_rms_px_mean")
    report["gates"] += [
        {
            "id": "G-07",
            "level": "hard",
            "passed": result.rms <= opts.max_rms_px,
            "observed": round(result.rms, 4),
            "threshold": opts.max_rms_px,
            "message": f"in-sample RMS {result.rms:.3f} px (accept <= {opts.max_rms_px} px)",
        },
        {
            "id": "G-08",
            "level": "hard",
            "passed": holdout_mean is not None and holdout_mean <= opts.max_holdout_rms_px,
            "observed": None if holdout_mean is None else round(holdout_mean, 4),
            "threshold": opts.max_holdout_rms_px,
            "message": "held-out reprojection RMS "
            + (
                "not computed (need >= 4 views)"
                if holdout_mean is None
                else f"{holdout_mean:.3f} px"
            )
            + f" (accept <= {opts.max_holdout_rms_px} px)",
        },
    ]

    setup_block, setup_warnings = resolve_setup(opts.setup, run.all_metadata)
    settings_block, settings_warnings = settings_summary(run.all_metadata)
    board_raw = _board_identity(board_json)
    # Ordered so the identity and the usable result come first in the file.
    ordered: dict[str, Any] = {
        "schema": report.pop("schema"),
        "accepted": None,
        "tool": {
            "name": "gross-photography-calibration",
            "package": "charuco_calib",
            "version": __version__,
        },
        "created_utc": report.pop("created_utc"),
        "image_frame": report.pop("image_frame"),
        "source_format": fmt,
    }
    if opts.frame == "upright":
        ordered["upright_orientation"] = next(iter(orientations))
    ordered["camera"] = report.pop("camera")
    ordered["capture_setup"] = setup_block
    ordered["camera_settings"] = settings_block
    report["board"] |= board_raw
    ordered |= report
    ordered["warnings"] = setup_warnings + settings_warnings + ordered["warnings"]
    report = ordered

    hard_failed = [g for g in report["gates"] if g["level"] == "hard" and not g["passed"]]
    geometry_ids = {r.id for r in gate.results}
    if any(g["id"] not in geometry_ids for g in hard_failed):
        names = ", ".join(g["id"] for g in hard_failed if g["id"] not in geometry_ids)
        return _rejected(report, EXIT_QUALITY, f"quality gate(s) failed: {names}")
    if not gate.passed:
        return _rejected(report, EXIT_DEGENERATE, f"geometry gate failed: {gate.failure_summary()}")
    report["accepted"] = True
    return CalibOutcome(
        EXIT_OK,
        "all gates passed" + (" (geometry overridden; units_invalid)" if gate.overridden else ""),
        report,
    )


def _board_identity(board_json: Path) -> dict[str, Any]:
    import json

    raw = json.loads(Path(board_json).read_text(encoding="utf-8"))
    return {k: raw[k] for k in ("board_id", "name") if k in raw}


def _rejected(report: dict[str, Any], code: int, message: str) -> CalibOutcome:
    """Mark the report unusable: ``gpcal undistort`` and ``gpcal check`` refuse it."""
    report["accepted"] = False
    report["rejected_reason"] = message
    return CalibOutcome(code, message, report)
