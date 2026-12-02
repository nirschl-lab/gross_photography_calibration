"""Optional description of the capture setup, embedded in the calibration JSON.

Every field is optional. Fields the user leaves empty are filled from the frames' EXIF
where possible (camera, serial, lens, focal length, aperture, image format), and each
value records where it came from (``user`` or ``exif``). When a user value disagrees with
the EXIF, both are kept and a warning is raised; nothing is refused.

This replaces the Nikon-specific rig registry of ``gross_neuropathology``: camera
settings are **recorded, never enforced**, so any camera brand can be calibrated. A few
settings that change image geometry (in-camera distortion correction, autofocus, mixed
values across frames) raise advisory warnings when the EXIF shows them.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .exifio import CaptureMetadata
from .images import source_format

SETUP_SCHEMA = "charuco_calib/capture_setup/1"


class SetupError(ValueError):
    """A capture-setup file or option is invalid."""


@dataclass
class CaptureSetup:
    # Who and where
    setup_id: str | None = None  # a short name for this rig, e.g. "gross-room-stand-1"
    institution: str | None = None
    operator: str | None = None
    # Copy stand and geometry
    copy_stand: str | None = None  # make/model of the copy stand or mount
    column_height_mm: float | None = None  # camera height setting on the column
    working_distance_mm: float | None = None  # lens front (or sensor plane) to specimen plane
    working_distance_reference: str | None = None  # "lens front" or "sensor plane"
    # Camera and lens
    camera_make: str | None = None
    camera_model: str | None = None
    body_serial: str | None = None
    lens_make: str | None = None
    lens_model: str | None = None
    lens_serial: str | None = None
    focal_length_mm: float | None = None
    aperture_f: float | None = None
    focus_mode: str | None = None  # e.g. "manual, focused at specimen plane, ring taped"
    image_format: str | None = None  # jpeg, tiff, png or raw
    # Conditions
    lighting: str | None = None
    board_mounting: str | None = None  # e.g. "matte paper on 5 mm foam board"
    notes: str | None = None
    #: Anything else worth keeping (free-form mapping).
    extra: dict[str, Any] = field(default_factory=dict)

    NUMERIC = ("column_height_mm", "working_distance_mm", "focal_length_mm", "aperture_f")

    def __post_init__(self) -> None:
        for name in self.NUMERIC:
            value = getattr(self, name)
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError) as exc:
                raise SetupError(f"{name} must be a number; got {value!r}") from exc
            if not math.isfinite(value) or value <= 0:
                raise SetupError(f"{name} must be positive; got {value}")
            setattr(self, name, value)
        if not isinstance(self.extra, dict):
            raise SetupError("extra must be a mapping")

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], source: str = "setup") -> CaptureSetup:
        unknown = sorted(set(data) - set(cls.field_names()) - {"schema"})
        if unknown:
            raise SetupError(
                f"{source}: unknown field(s) {unknown}; known fields: {cls.field_names()} "
                "(put anything else under 'extra')"
            )
        return cls(**{k: v for k, v in data.items() if k != "schema"})

    @classmethod
    def from_file(cls, path: Path) -> CaptureSetup:
        """Read a YAML (``.yaml``/``.yml``) or JSON setup file."""
        try:
            text = Path(path).read_text(encoding="utf-8")
            if Path(path).suffix.lower() in {".yaml", ".yml"}:
                import yaml

                data = yaml.safe_load(text) or {}
            else:
                data = json.loads(text)
        except Exception as exc:  # noqa: BLE001 - any read/parse problem is an input error
            raise SetupError(f"{path}: cannot be read ({exc})") from exc
        if not isinstance(data, dict):
            raise SetupError(f"{path}: must contain a mapping of field: value")
        return cls.from_mapping(data, source=str(path))

    def merged(self, overrides: Mapping[str, Any]) -> CaptureSetup:
        """A copy with every non-None override applied (command-line options win)."""
        data = asdict(self)
        data.update({k: v for k, v in overrides.items() if v is not None})
        return CaptureSetup(**data)


#: Setup field -> function reading it from one frame's metadata.
_EXIF_FIELDS = {
    "camera_make": lambda m: m.make,
    "camera_model": lambda m: m.model,
    "body_serial": lambda m: m.body_serial,
    "lens_model": lambda m: m.lens,
    "focal_length_mm": lambda m: m.focal_length_mm,
    "aperture_f": lambda m: m.f_number,
}


def _image_format(path: Path) -> str:
    if source_format(path) == "raw":
        return "raw"
    suffix = path.suffix.lower().lstrip(".")
    return {"jpg": "jpeg", "tif": "tiff"}.get(suffix, suffix)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= 0.01 * max(1.0, abs(float(b)))
    return str(a).strip().lower() == str(b).strip().lower()


def resolve_setup(
    setup: CaptureSetup, metadata: Iterable[CaptureMetadata]
) -> tuple[dict[str, Any], list[str]]:
    """The ``capture_setup`` block for the report, and any warnings.

    Empty fields are filled from EXIF when every frame agrees on a value.
    """
    frames = list(metadata)
    values = asdict(setup)
    sources = {k: "user" for k, v in values.items() if v not in (None, {}) and k != "extra"}
    conflicts: list[dict[str, Any]] = []
    warnings: list[str] = []
    observed: dict[str, Any] = {}
    for name, read in _EXIF_FIELDS.items():
        seen = {read(m) for m in frames} - {None}
        if len(seen) == 1:
            observed[name] = seen.pop()
    formats = {_image_format(m.path) for m in frames}
    if len(formats) == 1:
        observed["image_format"] = formats.pop()
    for name, exif_value in observed.items():
        user_value = values.get(name)
        if user_value is None:
            values[name] = exif_value
            sources[name] = "exif"
        elif not _same(user_value, exif_value):
            conflicts.append({"field": name, "user": user_value, "exif": exif_value})
            warnings.append(
                f"capture setup: {name} was given as {user_value!r} but the EXIF says "
                f"{exif_value!r}; both are recorded, please check"
            )
    return (
        {"schema": SETUP_SCHEMA, **values, "sources": sources, "conflicts": conflicts},
        warnings,
    )


# -- advisory camera-settings summary (never enforced) ---------------------------------

#: Values that, if seen, mean in-camera processing changed image geometry or focus.
_GEOMETRY_WARNINGS = {
    "distortion_control": (
        {"on"},
        "in-camera distortion correction was ON; turn it off and "
        "recalibrate, or the model describes already-corrected pixels",
    ),
    "vignette_control": (
        {"low", "normal", "high"},
        "in-camera vignette control was on (tone only; geometry is unaffected)",
    ),
}


def settings_summary(metadata: Iterable[CaptureMetadata]) -> tuple[dict[str, Any], list[str]]:
    """Per setting, the set of values seen across frames, plus advisory warnings.

    Standard EXIF (exposure program, white balance) is read for every brand; the Nikon
    MakerNote adds focus mode, Active D-Lighting, Picture Control, vignette and
    distortion control. Settings a camera does not record are simply absent.
    """
    frames = list(metadata)
    seen: dict[str, set[str]] = {}
    for m in frames:
        for name, value in (m.settings or {}).items():
            if value is not None:
                seen.setdefault(name, set()).add(str(value))
    summary = {name: sorted(values) for name, values in sorted(seen.items())}
    warnings: list[str] = []
    for name, (bad, message) in _GEOMETRY_WARNINGS.items():
        if seen.get(name, set()) & bad:
            warnings.append(f"camera settings: {message}")
    focus = {v.lower() for v in seen.get("focus_mode", set())}
    if any(v.startswith("af") for v in focus):
        warnings.append(
            "camera settings: autofocus was on for some frames; focus changes the focal "
            "length slightly. Focus manually at the specimen plane and leave it fixed"
        )
    for name in ("exposure_program", "white_balance_mode", "focus_mode", "picture_control"):
        if len(seen.get(name, set())) > 1:
            warnings.append(f"camera settings: {name} changed between frames {sorted(seen[name])}")
    return {"recorded_only": True, "values_seen": summary}, warnings


SETUP_TEMPLATE = """\
# Capture setup for `gpcal calibrate --setup setup.yaml`. Every field is optional.
# Empty camera/lens fields are filled from the photos' EXIF; values you type here win,
# and any disagreement with the EXIF is recorded as a warning.
schema: charuco_calib/capture_setup/1

setup_id: gross-room-stand-1        # a short name for this camera + stand combination
institution: null
operator: null

copy_stand: null                    # e.g. "Kaiser RS 2 XA, 1 m column"
column_height_mm: null              # the column setting used, if it has a scale
working_distance_mm: null           # measured, e.g. lens front to the specimen plane
working_distance_reference: lens front

camera_make: null                   # from EXIF if left empty
camera_model: null
body_serial: null
lens_make: null
lens_model: null
lens_serial: null
focal_length_mm: null
aperture_f: null                    # e.g. 8 for f/8
focus_mode: manual, focused at the specimen plane, ring taped
image_format: null                  # jpeg, tiff, png or raw (from the files if empty)

lighting: null                      # e.g. "two LED panels at 45 deg, cross-polarized"
board_mounting: null                # e.g. "matte paper on 5 mm foam board"
notes: null

extra: {}                           # anything else, as key: value pairs
"""
