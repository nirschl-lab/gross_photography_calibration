# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/geometry.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/geometry.py. Local changes: UPSTREAM.md.
"""ChArUco board geometry and print-scale handling.

The board JSON written by ``charuco-board-maker`` describes the *design*
geometry of the target. When the SVG is printed with "fit to page" onto a
smaller sheet, every length is multiplied by one uniform factor. This module
resolves that factor and returns a :class:`BoardSpec` whose ``square_mm`` is the
physical size of a printed square.

Scale and camera calibration
----------------------------
Perspective projection is homogeneous in the object coordinates: scaling every
object point by ``s`` and the translation vector by ``s`` reproduces exactly the
same image points. The camera matrix and the distortion coefficients are
therefore invariant to the print scale. The scale only fixes the *units* of the
recovered extrinsics (and anything derived from them, such as working distance
or mm-per-pixel). Getting it wrong does not corrupt undistortion; it corrupts
metric measurement.

Two-axis print scale
--------------------
A print can be scaled differently in x and y (driver rounding, paper feed). The board
can therefore carry ``y_over_x``, the printed y length of a square divided by its x
length; object points get their y coordinate multiplied by it. The two spans are
measured separately (``measured_span_x_mm``/``measured_span_y_mm``), and a print whose
axes differ by more than ``ANISOTROPY_LIMIT`` should be reprinted, as for the board.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

#: A print whose x and y scales differ by more than this fraction should be reprinted.
ANISOTROPY_LIMIT = 0.002

logger = logging.getLogger(__name__)

MM_PER_INCH = 25.4

#: Nominal sheet sizes in millimetres, given as (short_edge, long_edge).
PAPER_SIZES_MM: dict[str, tuple[float, float]] = {
    "letter": (215.9, 279.4),
    "legal": (215.9, 355.6),
    "tabloid": (279.4, 431.8),
    "a4": (210.0, 297.0),
    "a3": (297.0, 420.0),
}


class BoardConfigError(ValueError):
    """Raised when a board configuration is internally inconsistent."""


@dataclass(frozen=True)
class BoardSpec:
    """Physical geometry of a printed ChArUco target.

    ``square_mm`` and ``marker_mm`` are the *printed* sizes. ``margin_mm`` is
    the quiet zone around the active board on the printed page; it is carried
    for reporting only and does not enter the object-point model.
    """

    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    dictionary: str
    ids: tuple[int, ...]
    legacy_pattern: bool = False
    margin_mm: float = 0.0
    y_over_x: float = 1.0  # printed y square length / x square length (two-axis scale)

    def __post_init__(self) -> None:
        if self.squares_x < 2 or self.squares_y < 2:
            raise BoardConfigError(
                f"squares_x and squares_y must be >= 2; got {self.squares_x} x {self.squares_y}"
            )
        for name in ("square_mm", "marker_mm"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise BoardConfigError(f"{name} must be positive and finite; got {value}")
        if not math.isfinite(self.y_over_x) or not 0.9 < self.y_over_x < 1.1:
            raise BoardConfigError(f"y_over_x must be close to 1; got {self.y_over_x}")
        if self.marker_mm >= self.square_mm:
            raise BoardConfigError(
                f"marker_mm ({self.marker_mm}) must be smaller than square_mm ({self.square_mm})"
            )
        if len(set(self.ids)) != len(self.ids):
            raise BoardConfigError("marker ids must be unique")
        expected = self.n_markers
        if len(self.ids) != expected:
            raise BoardConfigError(
                f"board {self.squares_x}x{self.squares_y} needs {expected} marker ids; "
                f"got {len(self.ids)}"
            )

    # -- derived quantities -------------------------------------------------
    @property
    def n_markers(self) -> int:
        return (self.squares_x * self.squares_y) // 2

    @property
    def n_corners(self) -> int:
        """Number of interior chessboard (ChArUco) corners."""
        return (self.squares_x - 1) * (self.squares_y - 1)

    @property
    def board_width_mm(self) -> float:
        return self.squares_x * self.square_mm

    @property
    def board_height_mm(self) -> float:
        return self.squares_y * self.square_mm * self.y_over_x

    def scale_object_points(self, object_points: np.ndarray) -> np.ndarray:
        """Apply the two-axis print scale to OpenCV board object points (y only)."""
        points = np.array(object_points, dtype=np.float32, copy=True)
        points.reshape(-1, 3)[:, 1] *= np.float32(self.y_over_x)
        return points

    @property
    def page_width_mm(self) -> float:
        return self.board_width_mm + 2 * self.margin_mm

    @property
    def page_height_mm(self) -> float:
        return self.board_height_mm + 2 * self.margin_mm

    def build(self) -> cv2.aruco.CharucoBoard:
        """Instantiate the OpenCV board with object points in millimetres."""
        attr = getattr(cv2.aruco, self.dictionary, None)
        if not isinstance(attr, int):
            raise BoardConfigError(f"unknown ArUco dictionary {self.dictionary!r}")
        dictionary = cv2.aruco.getPredefinedDictionary(attr)
        board = cv2.aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            float(self.square_mm),
            float(self.marker_mm),
            dictionary,
            np.asarray(self.ids, dtype=np.int32),
        )
        board.setLegacyPattern(self.legacy_pattern)
        return board

    def to_dict(self) -> dict[str, Any]:
        return {
            "squares_x": self.squares_x,
            "squares_y": self.squares_y,
            "square_mm": self.square_mm,
            "marker_mm": self.marker_mm,
            "dictionary": self.dictionary,
            "legacy_pattern": self.legacy_pattern,
            "margin_mm": self.margin_mm,
            "y_over_x": self.y_over_x,
            "ids": list(self.ids),
            "board_width_mm": self.board_width_mm,
            "board_height_mm": self.board_height_mm,
            "n_corners": self.n_corners,
            "n_markers": self.n_markers,
        }


@dataclass(frozen=True)
class PrintScale:
    """The uniform factor applied to the design geometry by printing."""

    factor: float
    method: str
    detail: dict[str, Any]
    y_over_x: float = 1.0

    @property
    def reprint(self) -> bool:
        """True when a two-axis measurement shows the axes differ beyond the limit."""
        return bool(self.detail.get("verdict") == "reprint")

    def to_dict(self) -> dict[str, Any]:
        return {
            "factor": self.factor,
            "method": self.method,
            "y_over_x": self.y_over_x,
            **self.detail,
        }


def load_board_json(path: Path) -> tuple[BoardSpec, dict[str, Any]]:
    """Load the design geometry from a charuco-board-maker JSON file."""
    raw = json.loads(Path(path).read_text())
    required = ("squares_x", "squares_y", "square_mm", "marker_mm", "dictionary", "ids")
    missing = [key for key in required if key not in raw]
    if missing:
        raise BoardConfigError(f"{path}: missing required keys {missing}")
    spec = BoardSpec(
        squares_x=int(raw["squares_x"]),
        squares_y=int(raw["squares_y"]),
        square_mm=float(raw["square_mm"]),
        marker_mm=float(raw["marker_mm"]),
        dictionary=str(raw["dictionary"]),
        ids=tuple(int(v) for v in raw["ids"]),
        legacy_pattern=bool(raw.get("legacy_pattern", False)),
        margin_mm=float(raw.get("margin_mm", 0.0)),
    )
    _warn_on_page_mismatch(spec, raw, path)
    _warn_on_opencv_version_mismatch(raw, path)
    return spec, raw


def _warn_on_page_mismatch(spec: BoardSpec, raw: dict[str, Any], path: Path) -> None:
    for key, derived in (
        ("page_width_mm", spec.page_width_mm),
        ("page_height_mm", spec.page_height_mm),
    ):
        if key in raw and not math.isclose(float(raw[key]), derived, rel_tol=1e-6):
            logger.warning(
                "%s: %s=%s disagrees with squares*square_mm+2*margin_mm=%s",
                path,
                key,
                raw[key],
                derived,
            )


def _warn_on_opencv_version_mismatch(raw: dict[str, Any], path: Path) -> None:
    """Warn when the installed OpenCV differs from the version the board was
    generated against. Non-fatal: the ``CharucoBoard`` /
    ``CharucoDetector`` / ``matchImagePoints`` API this package depends on has
    been stable across 4.8+, but a mismatch is worth a look if detection or
    calibration ever behaves unexpectedly.
    """
    recorded = raw.get("opencv_version")
    if recorded and str(recorded) != cv2.__version__:
        logger.warning(
            "%s: board JSON was generated against OpenCV %s; this environment "
            "has %s. The aruco API used here is stable across 4.8+, so this is "
            "informational.",
            path,
            recorded,
            cv2.__version__,
        )


def fit_to_paper_scale(
    page_width_mm: float,
    page_height_mm: float,
    paper: str = "letter",
    printable_margin_mm: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Uniform scale a "fit to page" print applies to an oversized page.

    Both sheet orientations are tried and the larger feasible scale is
    returned, which is what print drivers do when the user allows rotation.

    ``printable_margin_mm`` models the unprintable border of the device. Most
    drivers fit to the *imageable area*, not to the sheet, so the default of
    0 mm gives an upper bound on the true scale.
    """
    key = paper.lower()
    if key not in PAPER_SIZES_MM:
        raise BoardConfigError(f"unknown paper {paper!r}; choose from {sorted(PAPER_SIZES_MM)}")
    if printable_margin_mm < 0:
        raise BoardConfigError("printable_margin_mm must be >= 0")
    short, long = PAPER_SIZES_MM[key]
    usable_short = short - 2 * printable_margin_mm
    usable_long = long - 2 * printable_margin_mm
    if usable_short <= 0:
        raise BoardConfigError("printable_margin_mm consumes the whole sheet")

    portrait = min(usable_short / page_width_mm, usable_long / page_height_mm)
    landscape = min(usable_long / page_width_mm, usable_short / page_height_mm)
    if landscape >= portrait:
        factor, orientation = landscape, "landscape"
    else:
        factor, orientation = portrait, "portrait"
    detail = {
        "paper": key,
        "paper_short_edge_mm": short,
        "paper_long_edge_mm": long,
        "printable_margin_mm": printable_margin_mm,
        "orientation": orientation,
        "source_page_width_mm": page_width_mm,
        "source_page_height_mm": page_height_mm,
        "printed_page_width_mm": page_width_mm * factor,
        "printed_page_height_mm": page_height_mm * factor,
    }
    return factor, detail


def resolve_print_scale(
    spec: BoardSpec,
    *,
    measured_square_mm: float | None = None,
    measured_span_mm: float | None = None,
    measured_span_squares: int | None = None,
    fit_paper: str | None = None,
    printable_margin_mm: float = 0.0,
    measured_span_x_mm: float | None = None,
    measured_span_x_squares: int | None = None,
    measured_span_y_mm: float | None = None,
    measured_span_y_squares: int | None = None,
) -> PrintScale:
    """Choose the print scale from the most trustworthy source available.

    Precedence: spans measured on both axes, then a measured span over several
    squares, then a single measured square, then a nominal fit-to-page
    calculation, then no scaling.
    """
    if measured_span_x_mm is not None or measured_span_y_mm is not None:
        if None in (measured_span_x_mm, measured_span_y_mm) or not (
            measured_span_x_squares and measured_span_y_squares
        ):
            raise BoardConfigError("a two-axis measurement needs both spans and both square counts")
        assert measured_span_x_mm is not None and measured_span_y_mm is not None
        if measured_span_x_mm <= 0 or measured_span_y_mm <= 0:
            raise BoardConfigError("measured spans must be positive")
        sx = measured_span_x_mm / measured_span_x_squares / spec.square_mm
        sy = measured_span_y_mm / measured_span_y_squares / spec.square_mm
        anisotropy = abs(sx - sy)
        return PrintScale(
            factor=sx,
            method="measured_two_axis",
            y_over_x=sy / sx,
            detail={
                "measured_span_x_mm": measured_span_x_mm,
                "measured_span_x_squares": measured_span_x_squares,
                "measured_span_y_mm": measured_span_y_mm,
                "measured_span_y_squares": measured_span_y_squares,
                "scale_x": round(sx, 6),
                "scale_y": round(sy, 6),
                "anisotropy": round(anisotropy, 6),
                "anisotropy_limit": ANISOTROPY_LIMIT,
                "verdict": "reprint" if anisotropy > ANISOTROPY_LIMIT else "pass",
            },
        )
    if measured_span_mm is not None:
        if not measured_span_squares:
            raise BoardConfigError("measured_span_mm requires measured_span_squares (>0)")
        if measured_span_mm <= 0:
            raise BoardConfigError("measured_span_mm must be positive")
        printed_square = measured_span_mm / measured_span_squares
        return PrintScale(
            factor=printed_square / spec.square_mm,
            method="measured_span",
            detail={
                "measured_span_mm": measured_span_mm,
                "measured_span_squares": measured_span_squares,
                "printed_square_mm": printed_square,
            },
        )
    if measured_square_mm is not None:
        if measured_square_mm <= 0:
            raise BoardConfigError("measured_square_mm must be positive")
        return PrintScale(
            factor=measured_square_mm / spec.square_mm,
            method="measured_square",
            detail={"printed_square_mm": measured_square_mm},
        )
    if fit_paper is not None:
        factor, detail = fit_to_paper_scale(
            spec.page_width_mm,
            spec.page_height_mm,
            paper=fit_paper,
            printable_margin_mm=printable_margin_mm,
        )
        detail["warning"] = (
            "Nominal fit-to-page estimate. Printer margins and driver rounding "
            "typically make the true scale a few percent smaller. Measure the "
            "print for metric work."
        )
        return PrintScale(factor=factor, method="fit_to_paper", detail=detail)
    return PrintScale(factor=1.0, method="none", detail={})


def apply_scale(spec: BoardSpec, scale: PrintScale) -> BoardSpec:
    """Return a copy of ``spec`` with all lengths multiplied by the scale."""
    if scale.factor <= 0:
        raise BoardConfigError(f"print scale must be positive; got {scale.factor}")
    return replace(
        spec,
        square_mm=spec.square_mm * scale.factor,
        marker_mm=spec.marker_mm * scale.factor,
        margin_mm=spec.margin_mm * scale.factor,
        y_over_x=scale.y_over_x,
    )


def load_scaled_board(
    path: Path,
    *,
    measured_square_mm: float | None = None,
    measured_span_mm: float | None = None,
    measured_span_squares: int | None = None,
    fit_paper: str | None = None,
    printable_margin_mm: float = 0.0,
    measured_span_x_mm: float | None = None,
    measured_span_x_squares: int | None = None,
    measured_span_y_mm: float | None = None,
    measured_span_y_squares: int | None = None,
) -> tuple[BoardSpec, PrintScale, dict[str, Any]]:
    """Load a board JSON and apply the resolved print scale."""
    design, raw = load_board_json(path)
    scale = resolve_print_scale(
        design,
        measured_square_mm=measured_square_mm,
        measured_span_mm=measured_span_mm,
        measured_span_squares=measured_span_squares,
        fit_paper=fit_paper,
        printable_margin_mm=printable_margin_mm,
        measured_span_x_mm=measured_span_x_mm,
        measured_span_x_squares=measured_span_x_squares,
        measured_span_y_mm=measured_span_y_mm,
        measured_span_y_squares=measured_span_y_squares,
    )
    return apply_scale(design, scale), scale, raw
