"""Standard boards, board maker and two-axis print scale."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from charuco_calib.board_maker import board_svg, default_spec, write_standard_boards
from charuco_calib.boards import STANDARD_BOARDS, resolve_board_json
from charuco_calib.calibrate import match_points
from charuco_calib.detect import detect, make_detector
from charuco_calib.geometry import (
    BoardConfigError,
    apply_scale,
    load_scaled_board,
    resolve_print_scale,
)

ROOT = Path(__file__).resolve().parents[1]
BOARD_JSON = ROOT / "boards" / "charuco_M_9x7_25mm.json"


def test_committed_boards_match_maker(tmp_path) -> None:
    write_standard_boards(tmp_path, pdf=False)
    for std in STANDARD_BOARDS.values():
        for ext in (".svg", ".json"):
            made = (tmp_path / f"{std.stem}{ext}").read_text()
            assert made == (ROOT / "boards" / f"{std.stem}{ext}").read_text(), std.stem
        assert (ROOT / "boards" / f"{std.stem}.pdf").is_file()


def test_board_m_is_the_gross_neuropathology_board() -> None:
    """Same geometry and ids as gross_neuropathology's charuco_9x7_25mm, so calibrations
    are interchangeable."""
    data = json.loads(BOARD_JSON.read_text())
    assert (data["squares_x"], data["squares_y"], data["square_mm"], data["marker_mm"]) == (
        9,
        7,
        25.0,
        18.0,
    )
    assert data["ids"] == list(range(31)) and data["dictionary"] == "DICT_5X5_100"
    assert (data["page_width_mm"], data["page_height_mm"]) == (250.0, 200.0)


def test_standard_boards_use_disjoint_ids_and_fit_their_paper() -> None:
    ids = [set(b.spec.ids) for b in STANDARD_BOARDS.values()]
    assert sum(len(s) for s in ids) == len(set().union(*ids)) and max(set().union(*ids)) < 100
    paper_landscape = {"S": (279.4, 215.9), "M": (279.4, 215.9), "L": (420.0, 279.4)}
    for key, b in STANDARD_BOARDS.items():
        spec = b.spec
        assert spec.squares_x % 2 == 1 and spec.squares_y % 2 == 1  # black corners
        w, h = paper_landscape[key]
        assert spec.page_width_mm <= w and spec.page_height_mm <= h
        lo, hi = b.fov_width_mm
        assert 0.35 < spec.board_width_mm / hi < spec.board_width_mm / lo < 0.75


def test_resolve_board_names() -> None:
    assert resolve_board_json("m") == resolve_board_json("standard") == BOARD_JSON
    assert resolve_board_json("L").name == "charuco_L_11x7_35mm.json"
    with pytest.raises(BoardConfigError):
        resolve_board_json("XL")


@pytest.mark.parametrize("key", ["S", "M", "L"])
def test_svg_board_detects_completely_and_only_as_itself(key) -> None:
    cairosvg = pytest.importorskip("cairosvg")
    from PIL import Image

    std = STANDARD_BOARDS[key]
    spec = std.spec
    px_per_mm = 8
    w, h = round(spec.page_width_mm * px_per_mm), round(spec.page_height_mm * px_per_mm)
    png = cairosvg.svg2png(
        bytestring=board_svg(spec).encode(),
        output_width=w,
        output_height=h,
        background_color="white",
    )
    gray = np.array(Image.open(io.BytesIO(png)).convert("L"))
    det = detect(gray, make_detector(spec, (w, h)), Path("board.png"))
    assert det is not None and det.n_corners == spec.n_corners
    assert det.n_markers == spec.n_markers
    # Corners land where the design says.
    obj, img = match_points(det, spec.build(), spec)
    expected = (obj.reshape(-1, 3)[:, :2] + spec.margin_mm) * px_per_mm - 0.5
    assert np.abs(img.reshape(-1, 2) - expected).max() < 0.3
    for other in STANDARD_BOARDS.values():
        if other.board_id != key:
            assert detect(gray, make_detector(other.spec, (w, h)), Path("x.png")) is None


def test_custom_board_pixel_grid_is_enforced() -> None:
    from charuco_calib.geometry import BoardSpec

    bad = BoardSpec(5, 5, 20.0, 15.5, "DICT_4X4_50", tuple(range(12)), margin_mm=10.0)
    with pytest.raises(ValueError, match="divisible"):
        board_svg(bad)


def test_two_axis_scale() -> None:
    spec = default_spec()
    scale = resolve_print_scale(
        spec,
        measured_span_x_mm=224.55,
        measured_span_x_squares=9,
        measured_span_y_mm=174.70,
        measured_span_y_squares=7,
    )
    assert scale.method == "measured_two_axis" and not scale.reprint
    assert scale.factor == pytest.approx(0.998, abs=1e-6)
    assert scale.y_over_x == pytest.approx((174.70 / 175) / (224.55 / 225))
    printed = apply_scale(spec, scale)
    assert printed.board_width_mm == pytest.approx(224.55)
    assert printed.board_height_mm == pytest.approx(174.70)
    obj = np.array([[[25.0, 25.0, 0.0]]], dtype=np.float32)
    scaled = printed.scale_object_points(obj)
    assert scaled[0, 0, 0] == 25.0 and scaled[0, 0, 1] == pytest.approx(25 * printed.y_over_x)


def test_anisotropic_print_must_be_reprinted() -> None:
    scale = resolve_print_scale(
        default_spec(),
        measured_span_x_mm=225.0,
        measured_span_x_squares=9,
        measured_span_y_mm=174.4,
        measured_span_y_squares=7,
    )
    assert scale.reprint and scale.detail["anisotropy"] > 0.002


def test_two_axis_needs_both_spans() -> None:
    with pytest.raises(BoardConfigError):
        resolve_print_scale(default_spec(), measured_span_x_mm=225.0, measured_span_x_squares=9)


def test_load_scaled_board_two_axis() -> None:
    spec, scale, _ = load_scaled_board(
        BOARD_JSON,
        measured_span_x_mm=225.2,
        measured_span_x_squares=9,
        measured_span_y_mm=175.1,
        measured_span_y_squares=7,
    )
    assert spec.square_mm == pytest.approx(225.2 / 9)
    assert spec.y_over_x == scale.y_over_x != 1.0
