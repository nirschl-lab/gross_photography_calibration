# Provenance: nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/board_maker.py. Local changes: UPSTREAM.md.
"""Make printable ChArUco boards as SVG (and PDF) plus the board JSON that ``gpcal`` reads.

The SVG is an exact vectorization of OpenCV's own ``generateImage`` raster at an integer
scale (``PX_PER_MM`` px/mm), so square and marker geometry is identical to the board the
detector expects. Lengths must therefore be whole multiples of 1/14 mm, and each marker
bit must be a whole number of pixels.

The note in the top margin names the board; the note in the bottom margin gives the
spans to measure across the outer edges of the black corner squares.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .boards import STANDARD_BOARDS, StandardBoard
from .geometry import BoardSpec

PX_PER_MM = 14
FONT_MM = 2.4


def default_spec() -> BoardSpec:
    """The standard board M (9 x 7, 25 mm, ids 0-30)."""
    return STANDARD_BOARDS["M"].spec


def _rects(binary_black: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Exact rectangle cover of the black pixels: row runs merged down identical rows."""
    rects: list[tuple[int, int, int, int]] = []
    open_runs: dict[tuple[int, int], int] = {}  # (x0, x1) -> start row
    height = binary_black.shape[0]
    for y in range(height + 1):
        runs: set[tuple[int, int]] = set()
        if y < height:
            row = np.concatenate([[False], binary_black[y], [False]])
            edges = np.flatnonzero(row[1:] != row[:-1])
            runs = {(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)}
        for run in list(open_runs):
            if run not in runs:
                y0 = open_runs.pop(run)
                rects.append((run[0], y0, run[1] - run[0], y - y0))
        for run in runs:
            open_runs.setdefault(run, y)
    return sorted(rects, key=lambda r: (r[1], r[0]))


def _check_pixel_grid(spec: BoardSpec) -> None:
    for name in ("square_mm", "marker_mm", "margin_mm"):
        value = getattr(spec, name) * PX_PER_MM
        if abs(value - round(value)) > 1e-9:
            raise ValueError(f"{name} is not a whole number of pixels at {PX_PER_MM} px/mm")
    bits = int(spec.dictionary.split("_")[1].split("X")[0]) + 2  # DICT_5X5_100 -> 5 + border
    if round(spec.marker_mm * PX_PER_MM) % bits:
        raise ValueError(
            f"marker_mm x {PX_PER_MM} must be divisible by {bits} so every marker bit is "
            "a whole number of pixels"
        )


def board_svg(spec: BoardSpec, label: str | None = None) -> str:
    """The board as SVG at true size (mm), with a label and a print-check note."""
    if spec.y_over_x != 1.0:
        raise ValueError("make the design board, not a print-scaled one")
    _check_pixel_grid(spec)
    width_px = round(spec.board_width_mm * PX_PER_MM)
    height_px = round(spec.board_height_mm * PX_PER_MM)
    image = spec.build().generateImage((width_px, height_px), marginSize=0, borderBits=1)
    margin = round(spec.margin_mm * PX_PER_MM)
    page_w, page_h = width_px + 2 * margin, height_px + 2 * margin
    rects = _rects(image < 128)
    d = "".join(f"M{x + margin},{y + margin}h{w}v{h}h{-w}z" for x, y, w, h in rects)
    top = (
        f"{label + ' - ' if label else ''}ChArUco {spec.squares_x}x{spec.squares_y}, "
        f"{spec.square_mm:g} mm squares, {spec.dictionary} ids {spec.ids[0]}-{spec.ids[-1]}. "
        "Print at 100% (actual size)."
    )
    bottom = (
        "Check the print across the outer edges of the black corner squares: "
        f"x {spec.board_width_mm:.2f} mm, y {spec.board_height_mm:.2f} mm"
    )
    font = FONT_MM * PX_PER_MM
    attrs = f'font-family="Helvetica, Arial, sans-serif" font-size="{font:g}" fill="#555555"'
    # Baselines centred in the quiet zones above and below the board.
    y_top = round((margin + 0.7 * font) / 2)
    y_bottom = page_h - margin + y_top
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page_w / PX_PER_MM:g}mm" '
        f'height="{page_h / PX_PER_MM:g}mm" viewBox="0 0 {page_w} {page_h}">\n'
        f'  <rect width="{page_w}" height="{page_h}" fill="#ffffff"/>\n'
        f'  <path id="charuco" fill="#000000" shape-rendering="crispEdges" d="{d}"/>\n'
        f'  <text x="{margin}" y="{y_top}" {attrs}>{top}</text>\n'
        f'  <text x="{margin}" y="{y_bottom}" {attrs}>{bottom}</text>\n'
        "</svg>\n"
    )


def board_json(spec: BoardSpec, std: StandardBoard | None = None) -> dict[str, Any]:
    """Board description read by ``gpcal calibrate`` (the ARG board-maker format + extras)."""
    payload: dict[str, Any] = {}
    if std is not None:
        payload |= {
            "board_id": std.board_id,
            "name": std.name,
            "recommended_fov_width_mm": list(std.fov_width_mm),
            "paper": std.paper,
        }
    payload |= {
        "squares_x": spec.squares_x,
        "squares_y": spec.squares_y,
        "square_mm": spec.square_mm,
        "marker_mm": spec.marker_mm,
        "dictionary": spec.dictionary,
        "legacy_pattern": spec.legacy_pattern,
        "border_bits": 1,
        "margin_mm": spec.margin_mm,
        "ids": list(spec.ids),
        "board_width_mm": spec.board_width_mm,
        "board_height_mm": spec.board_height_mm,
        "page_width_mm": spec.page_width_mm,
        "page_height_mm": spec.page_height_mm,
        "print_check": {
            "x_span_squares": spec.squares_x,
            "x_span_mm": spec.board_width_mm,
            "y_span_squares": spec.squares_y,
            "y_span_mm": spec.board_height_mm,
            "note": "outer edges of the black corner squares; enter both with "
            "--measured-span-x-mm / --measured-span-y-mm",
        },
    }
    return payload


def write_pdf(svg: Path) -> Path | None:
    """Render the SVG to a PDF of the same page size, if cairosvg (and libcairo) is available."""
    try:
        import cairosvg
    except (ImportError, OSError):
        return None
    pdf = svg.with_suffix(".pdf")
    cairosvg.svg2pdf(url=str(svg), write_to=str(pdf))
    return pdf


def write_board(
    out_dir: Path,
    spec: BoardSpec | None = None,
    stem: str | None = None,
    *,
    standard: StandardBoard | None = None,
    pdf: bool = True,
) -> list[Path]:
    """Write ``<stem>.svg`` and ``<stem>.json`` (and ``<stem>.pdf`` when possible)."""
    if standard is not None:
        spec, stem = standard.spec, stem or standard.stem
    spec = spec or default_spec()
    stem = stem or f"charuco_{spec.squares_x}x{spec.squares_y}_{spec.square_mm:g}mm"
    label = f"Board {standard.board_id} ({standard.name})" if standard else None
    out_dir.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{stem}.svg"
    js = out_dir / f"{stem}.json"
    svg.write_text(board_svg(spec, label=label), encoding="utf-8")
    js.write_text(json.dumps(board_json(spec, standard), indent=2) + "\n", encoding="utf-8")
    written = [svg, js]
    if pdf and (made := write_pdf(svg)) is not None:
        written.append(made)
    return written


def write_standard_boards(out_dir: Path, *, pdf: bool = True) -> list[Path]:
    out: list[Path] = []
    for std in STANDARD_BOARDS.values():
        out += write_board(out_dir, standard=std, pdf=pdf)
    return out
