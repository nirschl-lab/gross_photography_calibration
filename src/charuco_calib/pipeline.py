# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/pipeline.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/pipeline.py. Local changes: UPSTREAM.md.
"""Detection over a directory of captures, shared by the command-line scripts."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from .detect import Detection, detect, draw_overlay, make_detector
from .exifio import CaptureMetadata, read_capture_metadata
from .geometry import BoardSpec
from .images import Frame, load_gray, load_image

logger = logging.getLogger(__name__)


@dataclass
class DetectionRun:
    """Outcome of detecting the board across a capture set."""

    detections: list[Detection]
    metadata: list[CaptureMetadata]
    rejected: list[dict[str, Any]]
    #: metadata of every frame read, including rejected ones (gross_neuropathology: the
    #: settings and optics checks must cover frames that were not used for fitting)
    all_metadata: list[CaptureMetadata] = field(default_factory=list)

    @property
    def image_sizes(self) -> set[tuple[int, int]]:
        return {d.image_size for d in self.detections}


class FrameReadError(ValueError):
    """A calibration frame whose metadata or pixels cannot be read."""


def _detect_one(
    path: Path,
    spec: BoardSpec,
    frame: Frame,
    min_corners: int,
    window_scale: int | None,
    min_marker_perimeter_rate: float | None,
) -> tuple[Detection | None, CaptureMetadata, str | None]:
    # name the frame that cannot be read, so
    # `gpcal calibrate` can refuse it as invalid input instead of crashing.
    try:
        metadata = read_capture_metadata(path)
        gray = load_gray(path, frame=frame, orientation=metadata.orientation)
    except Exception as exc:
        raise FrameReadError(f"{path.name}: {type(exc).__name__}: {exc}") from exc
    detector = make_detector(
        spec,
        (gray.shape[1], gray.shape[0]),
        scale=window_scale,
        min_marker_perimeter_rate=min_marker_perimeter_rate,
    )
    detection = detect(gray, detector, path)
    if detection is None:
        return None, metadata, "no ChArUco corners detected"
    if detection.n_corners < min_corners:
        return (
            None,
            metadata,
            f"only {detection.n_corners} corners (minimum {min_corners})",
        )
    return detection, metadata, None


def detect_directory(
    paths: Sequence[Path],
    spec: BoardSpec,
    *,
    frame: Frame = "sensor",
    min_corners: int = 20,
    window_scale: int | None = None,
    min_marker_perimeter_rate: float | None = None,
    workers: int = 1,
    diagnostics_dir: Path | None = None,
) -> DetectionRun:
    """Detect the board in every image, keeping per-image reasons for failures."""
    paths = [Path(p) for p in paths]
    arguments = [
        (p, spec, frame, min_corners, window_scale, min_marker_perimeter_rate) for p in paths
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_detect_one, *zip(*arguments, strict=True)))
    else:
        results = [_detect_one(*args) for args in arguments]

    detections: list[Detection] = []
    metadata: list[CaptureMetadata] = []
    rejected: list[dict[str, Any]] = []
    all_metadata = [meta for _, meta, _ in results]
    for path, (detection, meta, reason) in zip(paths, results, strict=True):
        if detection is None:
            logger.warning("%s: rejected (%s)", path.name, reason)
            rejected.append({"file": path.name, "reason": reason})
            continue
        logger.info(
            "%s: %d/%d ChArUco corners, %d/%d markers",
            path.name,
            detection.n_corners,
            spec.n_corners,
            detection.n_markers,
            spec.n_markers,
        )
        detections.append(detection)
        metadata.append(meta)

    if diagnostics_dir is not None and detections:
        write_overlays(detections, metadata, diagnostics_dir, frame=frame)
    return DetectionRun(
        detections=detections, metadata=metadata, rejected=rejected, all_metadata=all_metadata
    )


def write_overlays(
    detections: Iterable[Detection],
    metadata: Sequence[CaptureMetadata],
    directory: Path,
    *,
    frame: Frame = "sensor",
) -> None:
    """Write downscaled detection overlays for visual inspection."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    orientations = {m.path: m.orientation for m in metadata}
    for detection in detections:
        image = load_image(
            detection.path,
            frame=frame,
            orientation=orientations.get(detection.path, 1),
        )
        overlay = draw_overlay(image, detection)
        # staged and checked; `gpcal calibrate` preflights
        # these names, so an existing overlay is replaced only with --overwrite.
        dest = directory / overlay_name(detection.path)
        tmp = dest.with_name(f".{dest.stem}.tmp.jpg")
        if not cv2.imwrite(str(tmp), overlay, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            tmp.unlink(missing_ok=True)
            raise OSError(f"failed to write {dest}")
        tmp.replace(dest)


def overlay_name(path: Path) -> str:
    """File name of the detection overlay written for calibration frame ``path``."""
    return f"{Path(path).stem}_detected.jpg"
