# Provenance: nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/apply.py. Local changes: UPSTREAM.md.
"""Apply a calibration: ``gpcal check`` and ``gpcal undistort``.

Ported in part from ``autoradiography_image/scripts/03_charuco_undistort.py``. A photo is
undistorted only if it matches the calibration: same optics (camera, serial, lens, focal
length), same source format (raw or rgb), same image size in the calibrated frame, and,
for an upright-frame calibration, the same EXIF orientation. Camera settings are not
checked. Every photo is checked before any output is written, and existing outputs are
never overwritten without ``overwrite``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2

from charuco_calib._io import atomic_write_text, sha256_file
from charuco_calib.exifio import CaptureMetadata, copy_exif, read_capture_metadata
from charuco_calib.images import Frame, load_image, source_format
from charuco_calib.optics import compare_optics
from charuco_calib.undistort import (
    CalibrationFileError,
    CameraModel,
    apply_maps,
    build_maps,
    check_image_size,
    export_maps,
)

logger = logging.getLogger(__name__)
UNDISTORT_SCHEMA = "charuco_calib/undistort_manifest/1"


@dataclass
class PhotoCheck:
    path: Path
    metadata: CaptureMetadata
    problems: list[str]
    notes: list[str]

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.path.name,
            "ok": self.ok,
            "problems": self.problems,
            "notes": self.notes,
        }


#: Geometry-gate checks that an explicit override (with a fixed intrinsic) may waive;
#: the result is marked units_invalid but its undistortion map stays usable.
OVERRIDABLE_GATES = {"G-02a", "G-02b", "G-03"}


def rejection_reasons(report: dict[str, Any]) -> list[str]:
    """Why a calibration report must not be used (empty if it may be).

    ``gpcal calibrate`` writes its report even when it exits 3 or 4, for diagnosis. Such a
    report records ``accepted: false``; older or upstream reports are judged from their
    hard gates, where the geometry checks count as passed only if the gate was
    explicitly overridden.
    """
    if report.get("accepted") is False:
        return [str(report.get("rejected_reason") or "the calibration run did not pass its gates")]
    gate = (report.get("diagnostics") or {}).get("geometry_gate") or {}
    overridden = bool(gate.get("overridden"))
    return [
        f"hard gate {g.get('id')} failed: {g.get('message')}"
        for g in report.get("gates") or []
        if g.get("level") == "hard"
        and g.get("passed") is False
        and not (overridden and g.get("id") in OVERRIDABLE_GATES)
    ]


def load_calibration(path: Path, *, allow_rejected: bool = False) -> tuple[CameraModel, str]:
    """The camera model and the sha256 of the exact bytes it was loaded from.

    Refuses a report that failed its hard gates unless ``allow_rejected``.
    """
    before = sha256_file(path)
    model = CameraModel.from_json(path)
    if sha256_file(path) != before:
        raise CalibrationFileError(f"{path} changed while it was being loaded")
    reasons = rejection_reasons(model.source)
    if reasons and not allow_rejected:
        raise CalibrationFileError(
            f"{path.name} is a rejected calibration ({'; '.join(reasons)}); "
            "recalibrate, it cannot be used for processing"
        )
    return model, before


def decoded_size(path: Path) -> tuple[int, int] | None:
    """(width, height) of the pixels as stored, read from the image header, not from the
    EXIF PixelX/YDimension tags, which can be stale after a resize. For a
    NEF it is the demosaiced output size in the sensor frame."""
    try:
        if source_format(path) == "raw":
            import rawpy

            with rawpy.imread(str(path)) as raw:
                return int(raw.sizes.width), int(raw.sizes.height)
        from PIL import Image

        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:  # unreadable: the photo is refused in the preflight
        return None


def check_photo(path: Path, model: CameraModel) -> PhotoCheck:
    try:
        metadata = read_capture_metadata(path)
    except Exception as exc:  # unreadable metadata is an input refusal
        problem = f"metadata: cannot be read ({type(exc).__name__}: {exc})"
        return PhotoCheck(path, CaptureMetadata(path), [problem], [])
    problems: list[str] = []
    notes: list[str] = []
    if model.frame == "upright":
        want = model.source.get("upright_orientation")
        if want is None:
            problems.append(
                "orientation: the upright-frame calibration does not record its EXIF "
                "orientation; recalibrate or use a sensor-frame calibration"
            )
        elif metadata.orientation != want:
            problems.append(
                f"orientation: EXIF orientation {metadata.orientation} but the upright-frame "
                f"calibration was made at orientation {want}"
            )
    configurations = model.source.get("capture", {}).get("optics_configurations")
    mismatches, optics_notes = compare_optics(metadata.optics_key, configurations)
    notes += optics_notes
    problems += [f"optics: {m}" for m in mismatches]
    calib_format = model.source.get("source_format")
    if calib_format and source_format(path) != calib_format:
        problems.append(
            f"format: the photo is {source_format(path)} but the calibration is for {calib_format}"
        )
    size = decoded_size(path)
    if size is None:
        problems.append("size: the image header cannot be read")
    else:
        # In the upright frame the pixels are rotated by the EXIF orientation first;
        # orientations 5-8 swap width and height.
        expected = tuple(size)
        if model.frame == "upright" and metadata.orientation in (5, 6, 7, 8):
            expected = (size[1], size[0])
        if expected != model.image_size:
            problems.append(
                f"size: {expected[0]}x{expected[1]} in the {model.frame} frame but the "
                f"calibration is for {model.image_size[0]}x{model.image_size[1]}"
            )
    return PhotoCheck(path, metadata, problems, notes)


def undistort_photos(
    photos: list[Path],
    calibration: Path,
    out_dir: Path,
    *,
    alpha: float = 0.0,
    interpolation: str = "lanczos4",
    extension: str = ".jpg",
    jpeg_quality: int = 97,
    overwrite: bool = False,
    export_map_stem: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Undistort ``photos``; return (exit code, manifest). Exit 2 if any photo is refused."""
    model, calib_sha = load_calibration(calibration)
    checks = [check_photo(p, model) for p in photos]
    refused = [c for c in checks if not c.ok]
    manifest: dict[str, Any] = {
        "schema": UNDISTORT_SCHEMA,
        "calibration": {"file": calibration.name, "sha256": calib_sha},
        "alpha": alpha,
        "interpolation": interpolation,
        "frame": model.frame,
        "checks": [c.to_dict() for c in checks],
        "outputs": [],
    }
    if refused:
        return 2, manifest
    if model.source.get("scale", {}).get("units_valid") is False:
        manifest["warning"] = "the calibration has units_valid=false (geometry gate overridden)"
    maps = build_maps(model, alpha=alpha)
    manifest["new_camera_matrix"] = maps.new_camera_matrix.tolist()
    manifest["roi"] = list(maps.roi)
    # Preflight every destination, the manifest and the maps before writing anything, so a
    # refused batch leaves no partial outputs.
    targets = [(c, out_dir / f"{c.path.stem}_undistorted{extension}") for c in checks]
    planned = [dest for _, dest in targets] + [out_dir / "undistort_manifest.json"]
    if export_map_stem is not None:
        planned += [export_map_stem.with_suffix(".npz"), export_map_stem.with_suffix(".yml")]
    names = [p.name for p in planned]
    if len(set(names)) != len(names):
        return 2, {**manifest, "error": "two inputs map to the same output name"}
    existing = [p.name for p in planned if p.exists()]
    if existing and not overwrite:
        return 2, {**manifest, "error": f"{', '.join(existing)} exist(s); use --overwrite"}
    out_dir.mkdir(parents=True, exist_ok=True)
    description = (
        f"Undistorted with charuco_calib (calibration sha256={calib_sha}, alpha={alpha}, "
        f"frame={model.frame})"
    )
    # Stage every output as a temporary file and move them into place only once all have
    # decoded and written: a photo that fails to decode leaves no outputs.
    staged: list[tuple[Path, Path]] = []
    try:
        for check, dest in targets:
            frame = cast(Frame, model.frame)
            try:
                image = load_image(check.path, frame=frame, orientation=check.metadata.orientation)
                check_image_size(image, model, check.path)
            except Exception as exc:
                return 2, {**manifest, "error": f"{check.path.name} cannot be decoded: {exc}"}
            result = apply_maps(image, maps, interpolation=interpolation)
            params = (
                [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
                if extension in {".jpg", ".jpeg"}
                else []
            )
            tmp = dest.with_name(f".{dest.stem}.tmp{dest.suffix}")
            staged.append((tmp, dest))
            if not cv2.imwrite(str(tmp), result, params):
                raise OSError(f"failed to write {dest}")
            orientation = check.metadata.orientation if model.frame == "sensor" else 1
            copy_exif(check.path, tmp, orientation=orientation, description=description)
            manifest["outputs"].append(
                {"source": check.path.name, "output": dest.name, "sha256": sha256_file(tmp)}
            )
        if export_map_stem is not None:
            # The maps are staged with the photos: nothing is replaced
            # until every artefact has been written.
            staging_stem = export_map_stem.with_name(f".{export_map_stem.name}-staging")
            map_pairs = [
                (staging_stem.with_suffix(ext), export_map_stem.with_suffix(ext))
                for ext in (".npz", ".yml")
            ]
            staged += map_pairs  # registered first, so a failed export is cleaned up
            written = {p.suffix for p in export_maps(staging_stem, maps, model)}
            manifest["maps"] = [dest.name for _, dest in map_pairs if dest.suffix in written]
        for tmp, dest in staged:
            if tmp.exists():
                tmp.replace(dest)
        staged = []
    finally:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
    # The manifest is written last: it exists only for a complete output set.
    atomic_write_text(out_dir / "undistort_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return 0, manifest
