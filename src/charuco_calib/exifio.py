# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/exifio.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/exifio.py. Local changes: UPSTREAM.md.
"""EXIF access for calibration provenance and for tagging derived images.

Only ``piexif`` and ``Pillow`` are required. ``exiftool`` is used opportunistically
when it happens to be installed, but nothing depends on it.

A camera calibration is valid for one optical configuration: body, lens, focal
length, aperture and focus distance. The fields collected here exist so that
condition can be checked across a capture set rather than assumed.
"""

from __future__ import annotations

import json
import logging
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import piexif
from PIL import Image

logger = logging.getLogger(__name__)

#: EXIF Orientation -> (number of 90 deg CCW rotations to upright, mirrored)
_ORIENTATION_OPS: dict[int, tuple[int, bool]] = {
    1: (0, False),
    2: (0, True),
    3: (2, False),
    4: (2, True),
    5: (1, True),
    6: (3, False),  # "Rotate 90 CW": upright view needs 90 deg CW = 3 x CCW
    7: (3, True),
    8: (1, False),
}

#: Sensor width in mm for bodies we can identify, used only for optional
#: initial-guess seeding of the focal length in pixels.
SENSOR_WIDTH_MM: dict[str, float] = {
    "NIKON D850": 35.9,
    "NIKON D810": 35.9,
    "NIKON Z 7": 35.9,
    "NIKON Z 7_2": 35.9,
}

_NIKON_TAGS = {
    0x001D: "SerialNumber",
    0x0083: "LensTypeCode",
    0x0084: "LensMinMaxFocalAperture",
    0x00A7: "ShutterCount",
    # In-camera corrections and modes that change geometry
    # or tone. Layouts follow ExifTool's Nikon tag tables; confirm on a real frame with
    # `exiftool -Nikon:all` before relying on an "unknown" result.
    0x0005: "WhiteBalance",
    0x0007: "FocusMode",
    0x0022: "ActiveDLighting",
    0x0023: "PictureControlData",
    0x002A: "VignetteControl",
    0x002B: "DistortInfo",
}

_ADL = {0: "off", 1: "low", 3: "normal", 5: "high", 7: "extra_high", 0xFFFF: "auto"}
_VIGNETTE = {0: "off", 1: "low", 3: "normal", 5: "high"}
_DISTORTION = {0x00: "off", 0x01: "on", 0x11: "on"}

_TIFF_TYPES = {
    1: ("B", 1),
    2: ("s", 1),
    3: ("H", 2),
    4: ("I", 4),
    5: ("II", 8),
    7: ("B", 1),
    9: ("i", 4),
    10: ("ii", 8),
}


@dataclass(frozen=True)
class CaptureMetadata:
    """Capture parameters that determine whether a calibration transfers."""

    path: Path
    stored_size: tuple[int, int] | None = None  # (width, height) as stored
    orientation: int = 1
    make: str | None = None
    model: str | None = None
    body_serial: str | None = None
    lens: str | None = None
    focal_length_mm: float | None = None
    f_number: float | None = None
    exposure_time_s: float | None = None
    iso: int | None = None
    datetime_original: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    #: camera settings decoded from EXIF and the Nikon MakerNote (None = not found).
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def optics_key(self) -> tuple[Any, ...]:
        """Identity of the optical configuration for consistency checks."""
        return (
            self.model,
            self.body_serial,
            self.lens,
            None if self.focal_length_mm is None else round(self.focal_length_mm, 2),
            None if self.f_number is None else round(self.f_number, 2),
        )

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "file": self.path.name,
            "stored_size": list(self.stored_size) if self.stored_size else None,
            "orientation": self.orientation,
            "make": self.make,
            "model": self.model,
            "body_serial": self.body_serial,
            "lens": self.lens,
            "focal_length_mm": self.focal_length_mm,
            "f_number": self.f_number,
            "exposure_time_s": self.exposure_time_s,
            "iso": self.iso,
            "datetime_original": self.datetime_original,
        }
        if self.extra:
            data["extra"] = self.extra
        if self.settings:
            data["settings"] = self.settings
        return data


def _decode(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.split(b"\x00")[0].decode("ascii", "replace").strip() or None
    return value


def _rational(value: Any) -> float | None:
    if isinstance(value, tuple) and len(value) == 2 and value[1]:
        return value[0] / value[1]
    if isinstance(value, (int, float)):
        return float(value)
    return None


def parse_nikon_makernote(blob: bytes) -> dict[str, Any]:
    """Parse the few Nikon MakerNote tags that identify body and lens.

    Returns an empty dict for any note that is not a recognised Nikon type 3
    header, or that is truncated. Encrypted blocks (``LensData``, which holds
    the focus distance) are not attempted.
    """
    if not blob.startswith(b"Nikon\x00") or len(blob) < 18:
        return {}
    base = 10  # TIFF header starts after "Nikon\0" + version(2) + pad(2)
    order = blob[base : base + 2]
    if order not in (b"II", b"MM"):
        return {}
    end = "<" if order == b"II" else ">"
    try:
        ifd_offset = struct.unpack(end + "I", blob[base + 4 : base + 8])[0]
        count = struct.unpack(end + "H", blob[base + ifd_offset : base + ifd_offset + 2])[0]
    except struct.error:
        return {}

    out: dict[str, Any] = {}
    for index in range(count):
        start = base + ifd_offset + 2 + 12 * index
        entry = blob[start : start + 12]
        if len(entry) < 12:
            break
        tag, dtype, n = struct.unpack(end + "HHI", entry[:8])
        if tag not in _NIKON_TAGS or dtype not in _TIFF_TYPES:
            continue
        fmt, size = _TIFF_TYPES[dtype]
        n_bytes = size * n
        if n_bytes <= 4:
            raw = entry[8 : 8 + n_bytes]
        else:
            offset = struct.unpack(end + "I", entry[8:12])[0]
            raw = blob[base + offset : base + offset + n_bytes]
        if len(raw) < n_bytes:
            continue
        name = _NIKON_TAGS[tag]
        if dtype == 2:
            out[name] = raw.split(b"\x00")[0].decode("ascii", "replace").strip()
        elif dtype in (5, 10):
            values = struct.unpack(end + fmt * n, raw)
            out[name] = [
                values[i] / values[i + 1] if values[i + 1] else 0.0
                for i in range(0, len(values), 2)
            ]
        else:
            scalars = list(struct.unpack(end + fmt * n, raw))
            out[name] = scalars[0] if len(scalars) == 1 else scalars
    return out


def _lens_label(nikon: dict[str, Any]) -> str | None:
    values = nikon.get("LensMinMaxFocalAperture")
    if not isinstance(values, list) or len(values) != 4:
        return None
    fmin, fmax, amin, amax = values
    focal = f"{fmin:g}mm" if fmin == fmax else f"{fmin:g}-{fmax:g}mm"
    aperture = f"f/{amin:g}" if amin == amax else f"f/{amin:g}-{amax:g}"
    return f"{focal} {aperture}"


def _ascii(raw: Any, start: int, length: int) -> str | None:
    if not isinstance(raw, list | tuple) or len(raw) < start + length:
        return None
    chunk = bytes(int(v) & 0xFF for v in raw[start : start + length])
    text = chunk.split(b"\x00")[0].decode("ascii", "replace").strip()
    return text if text and text.isprintable() else None


def decode_settings(exif_ifd: dict[int, Any], nikon: dict[str, Any]) -> dict[str, Any]:
    """settings: exposure program, white balance, focus, Picture Control and the
    Nikon in-camera corrections. Recorded for provenance; never enforced."""
    program = exif_ifd.get(piexif.ExifIFD.ExposureProgram)
    wb_mode = exif_ifd.get(piexif.ExifIFD.WhiteBalance)
    adl = nikon.get("ActiveDLighting")
    vignette = nikon.get("VignetteControl")
    distort = nikon.get("DistortInfo")
    picture = nikon.get("PictureControlData")
    focus = nikon.get("FocusMode")
    return {
        "exposure_program": None
        if program is None
        else {1: "manual", 2: "program", 3: "aperture_priority", 4: "shutter_priority"}.get(
            int(program), f"other_{program}"
        ),
        "white_balance_mode": None if wb_mode is None else ("manual" if wb_mode == 1 else "auto"),
        "nikon_white_balance": nikon.get("WhiteBalance"),
        "focus_mode": None if focus is None else str(focus).strip().lower(),
        "active_d_lighting": None if adl is None else _ADL.get(int(adl), f"other_{adl}"),
        "vignette_control": None
        if vignette is None
        else _VIGNETTE.get(int(vignette), f"other_{vignette}"),
        "distortion_control": None
        if not isinstance(distort, list) or len(distort) < 5
        else _DISTORTION.get(int(distort[4]), f"other_{distort[4]}"),
        "picture_control": _ascii(picture, 4, 20),
    }


def read_capture_metadata(path: Path) -> CaptureMetadata:
    """Read capture metadata, falling back gracefully when tags are absent."""
    path = Path(path)
    try:
        exif = piexif.load(str(path))
    except Exception as exc:  # noqa: BLE001 - non-JPEG or damaged EXIF
        logger.warning("%s: could not read EXIF (%s)", path.name, exc)
        try:
            with Image.open(path) as image:
                return CaptureMetadata(path=path, stored_size=image.size)
        except Exception:  # noqa: BLE001 - e.g. a raw format Pillow cannot open
            return CaptureMetadata(path=path)

    zeroth = exif.get("0th", {})
    exif_ifd = exif.get("Exif", {})
    nikon = parse_nikon_makernote(exif_ifd.get(piexif.ExifIFD.MakerNote, b"") or b"")

    width = exif_ifd.get(piexif.ExifIFD.PixelXDimension)
    height = exif_ifd.get(piexif.ExifIFD.PixelYDimension)
    if width is None or height is None:
        try:
            with Image.open(path) as image:
                width, height = image.size
        except Exception:  # noqa: BLE001 - e.g. a raw format Pillow cannot open
            width = height = None

    serial = _decode(exif_ifd.get(piexif.ExifIFD.BodySerialNumber))
    if serial is None and "SerialNumber" in nikon:
        serial = str(nikon["SerialNumber"])
    lens = _decode(exif_ifd.get(piexif.ExifIFD.LensModel)) or _lens_label(nikon)

    extra: dict[str, Any] = {}
    if "ShutterCount" in nikon:
        extra["shutter_count"] = nikon["ShutterCount"]

    return CaptureMetadata(
        path=path,
        stored_size=None if width is None or height is None else (int(width), int(height)),
        orientation=int(zeroth.get(piexif.ImageIFD.Orientation, 1) or 1),
        make=_decode(zeroth.get(piexif.ImageIFD.Make)),
        model=_decode(zeroth.get(piexif.ImageIFD.Model)),
        body_serial=serial,
        lens=lens,
        focal_length_mm=_rational(exif_ifd.get(piexif.ExifIFD.FocalLength)),
        f_number=_rational(exif_ifd.get(piexif.ExifIFD.FNumber)),
        exposure_time_s=_rational(exif_ifd.get(piexif.ExifIFD.ExposureTime)),
        iso=exif_ifd.get(piexif.ExifIFD.ISOSpeedRatings),
        datetime_original=_decode(exif_ifd.get(piexif.ExifIFD.DateTimeOriginal)),
        extra=extra,
        settings=decode_settings(exif_ifd, nikon),
    )


def orientation_steps(orientation: int) -> tuple[int, bool]:
    """Return (90 deg CCW rotations, horizontal mirror) to reach upright view."""
    return _ORIENTATION_OPS.get(int(orientation), (0, False))


def copy_exif(
    source: Path,
    destination: Path,
    *,
    orientation: int | None = None,
    description: str | None = None,
) -> bool:
    """Copy EXIF from ``source`` onto ``destination`` (JPEG only).

    ``orientation`` overrides the Orientation tag, which must be done whenever
    the pixel data has been physically rotated. ``description`` is written to
    ImageDescription to record the processing provenance. Thumbnails are
    dropped because they no longer match the image.
    """
    if destination.suffix.lower() not in {".jpg", ".jpeg"}:
        return False
    try:
        exif = piexif.load(str(source))
        exif["thumbnail"] = None
        exif["1st"] = {}
        if orientation is not None:
            exif["0th"][piexif.ImageIFD.Orientation] = int(orientation)
        if description is not None:
            exif["0th"][piexif.ImageIFD.ImageDescription] = description.encode("ascii", "replace")
        with Image.open(destination) as image:
            size = image.size
        exif["Exif"][piexif.ExifIFD.PixelXDimension] = size[0]
        exif["Exif"][piexif.ExifIFD.PixelYDimension] = size[1]
        piexif.insert(piexif.dump(exif), str(destination))
    except Exception as exc:  # noqa: BLE001 - metadata must never break output
        logger.warning("%s: EXIF copy failed (%s)", destination.name, exc)
        return False
    return True


def exiftool_dump(path: Path, tags: list[str] | None = None) -> dict[str, Any] | None:
    """Return exiftool output when the binary is installed, else ``None``."""
    if shutil.which("exiftool") is None:
        return None
    command = ["exiftool", "-json", "-n"]
    command += [f"-{tag}" for tag in (tags or [])]
    command.append(str(path))
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        payload = json.loads(completed.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        logger.warning("exiftool failed on %s (%s)", path.name, exc)
        return None
    if not payload:
        return None
    record = dict(payload[0])
    record.pop("SourceFile", None)
    return record
