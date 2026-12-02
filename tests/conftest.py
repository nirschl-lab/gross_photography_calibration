"""Shared fixtures: the standard board M and synthetic frames with camera EXIF (Nikon
MakerNote by default, or plain EXIF for other brands). No real photos are needed."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import piexif
import pytest
from PIL import Image

from charuco_calib.board_maker import default_spec
from charuco_calib.geometry import BoardSpec  # noqa: F401


@pytest.fixture(scope="session")
def spec() -> BoardSpec:
    return default_spec()


def nikon_makernote(
    *,
    focus: str = "MANUAL",
    adl: int = 0,
    vignette: int = 0,
    distortion: int = 0,
    picture: str = "NEUTRAL",
    white_balance: str = "PRESET",
) -> bytes:
    """A minimal Nikon type-3 MakerNote with the D11 tags (little endian)."""
    entries: list[tuple[int, int, int, bytes]] = [
        (0x0005, 2, white_balance.encode() + b"\0"),
        (0x0007, 2, focus.encode() + b"\0"),
        (0x0022, 3, struct.pack("<H", adl)),
        (0x0023, 7, b"0200" + picture.encode().ljust(20, b"\0") + b"\0" * 34),
        (0x002A, 3, struct.pack("<H", vignette)),
        (0x002B, 7, b"0100" + bytes([distortion]) + b"\0" * 11),
    ]  # type: ignore[list-item]
    n = len(entries)
    data_offset = 8 + 2 + 12 * n + 4
    ifd = struct.pack("<H", n)
    data = b""
    for tag, dtype, payload in entries:
        count = len(payload) // (2 if dtype == 3 else 1)
        if len(payload) <= 4:
            ifd += struct.pack("<HHI", tag, dtype, count) + payload.ljust(4, b"\0")
        else:
            ifd += struct.pack("<HHII", tag, dtype, count, data_offset + len(data))
            data += payload + (b"\0" if len(payload) % 2 else b"")
    ifd += struct.pack("<I", 0)
    tiff = b"II*\x00" + struct.pack("<I", 8) + ifd + data
    return b"Nikon\x00\x02\x10\x00\x00" + tiff


def write_frame(
    path: Path,
    gray: np.ndarray,
    *,
    program: int = 1,
    wb: int = 1,
    model: str = "NIKON D850",
    make: str = "NIKON CORPORATION",
    makernote: bool = True,
    **makernote_tags: object,
) -> Path:
    exif = {
        "0th": {piexif.ImageIFD.Make: make.encode(), piexif.ImageIFD.Model: model.encode()},
        "Exif": {
            piexif.ExifIFD.ExposureProgram: program,
            piexif.ExifIFD.WhiteBalance: wb,
            piexif.ExifIFD.FocalLength: (600, 10),
            piexif.ExifIFD.FNumber: (80, 10),
            piexif.ExifIFD.LensModel: b"60mm f/2.8",
            piexif.ExifIFD.BodySerialNumber: b"0000000",
        },
    }
    if makernote:
        exif["Exif"][piexif.ExifIFD.MakerNote] = nikon_makernote(**makernote_tags)  # type: ignore[arg-type]
    Image.fromarray(gray).convert("RGB").save(path, quality=95, exif=piexif.dump(exif))
    return path
