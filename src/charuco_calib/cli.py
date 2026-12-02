"""``gpcal``: print a board, calibrate a camera, check and undistort photos.

    gpcal boards                         list the standard boards
    gpcal make-board                     (re)write the board SVG/JSON/PDF files
    gpcal setup-template > setup.yaml    an optional capture-setup file to fill in
    gpcal calibrate FRAMES/ -o calibration.json --board M --measured-span-x-mm ... ...
    gpcal check PHOTOS... --calibration calibration.json
    gpcal undistort PHOTOS... --calibration calibration.json --out-dir undistorted/
    gpcal selfcheck                      verify the install on synthetic ground truth

Exit codes: 0 ok, 2 invalid input, 3 quality gate failed, 4 degenerate capture geometry.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import click

from . import __version__

EXIT_INPUT = 2


def _fail(message: str, code: int = EXIT_INPUT) -> None:
    click.echo(f"error: {message}", err=True)
    sys.exit(code)


@click.group(context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100})
@click.version_option(__version__, prog_name="gpcal")
@click.option("-v", "--verbose", is_flag=True, help="show detection and fitting log messages")
def main(verbose: bool) -> None:
    """ChArUco camera calibration and undistortion for gross pathology photography."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(message)s"
    )


# -- boards ---------------------------------------------------------------------------


@main.command("boards")
def boards_cmd() -> None:
    """List the standard boards and which field of view each one suits."""
    from .boards import STANDARD_BOARDS, boards_dir

    folder = boards_dir()
    for b in STANDARD_BOARDS.values():
        spec = b.spec
        click.echo(
            f"{b.board_id}  {b.name:<9} {b.squares_x}x{b.squares_y} squares of {b.square_mm:g} mm  "
            f"board {spec.board_width_mm:g} x {spec.board_height_mm:g} mm  "
            f"page {spec.page_width_mm:g} x {spec.page_height_mm:g} mm"
        )
        click.echo(
            f"   field of view (photo long edge): {b.fov_width_mm[0]}-{b.fov_width_mm[1]} mm"
        )
        click.echo(f"   use: {b.use}")
        click.echo(f"   paper: {b.paper}")
        click.echo(f"   files: {folder / b.stem}.{{svg,pdf,json}}")


@main.command("make-board")
@click.option(
    "--out-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="where to write (default: the package's boards folder)",
)
@click.option(
    "--board",
    "board_key",
    default="all",
    show_default=True,
    help="S, M, L or all; or 'custom' with the options below",
)
@click.option("--squares-x", type=int, help="custom: squares along x (odd recommended)")
@click.option("--squares-y", type=int, help="custom: squares along y (odd recommended)")
@click.option("--square-mm", type=float, help="custom: square size in mm")
@click.option("--marker-mm", type=float, help="custom: marker size in mm (about 0.72 x square)")
@click.option("--margin-mm", type=float, default=12.5, show_default=True, help="custom: margin")
@click.option("--first-id", type=int, default=0, show_default=True, help="custom: first marker id")
@click.option("--no-pdf", is_flag=True, help="write SVG and JSON only")
def make_board_cmd(
    out_dir: Path | None,
    board_key: str,
    squares_x: int | None,
    squares_y: int | None,
    square_mm: float | None,
    marker_mm: float | None,
    margin_mm: float,
    first_id: int,
    no_pdf: bool,
) -> None:
    """Write printable board files (SVG, PDF if cairosvg is installed, and JSON).

    The standard boards are already in the repository's boards/ folder; use this to
    regenerate them or to make a custom board.
    """
    from .board_maker import write_board, write_standard_boards
    from .boards import boards_dir, get_standard
    from .geometry import BoardConfigError, BoardSpec

    target = out_dir or boards_dir()
    try:
        if board_key.lower() == "all":
            written = write_standard_boards(target, pdf=not no_pdf)
        elif board_key.lower() == "custom":
            if None in (squares_x, squares_y, square_mm, marker_mm):
                _fail("--board custom needs --squares-x, --squares-y, --square-mm, --marker-mm")
            assert squares_x and squares_y and square_mm and marker_mm
            n = squares_x * squares_y // 2
            spec = BoardSpec(
                squares_x,
                squares_y,
                square_mm,
                marker_mm,
                "DICT_5X5_100",
                tuple(range(first_id, first_id + n)),
                margin_mm=margin_mm,
            )
            if first_id + n > 100:
                _fail(
                    f"DICT_5X5_100 has ids 0-99; this board needs ids {first_id}-{first_id + n - 1}"
                )
            written = write_board(target, spec, pdf=not no_pdf)
        else:
            written = write_board(target, standard=get_standard(board_key), pdf=not no_pdf)
    except (BoardConfigError, ValueError) as exc:
        _fail(str(exc))
    for path in written:
        click.echo(f"wrote {path}")
    if not no_pdf and not any(p.suffix == ".pdf" for p in written):
        click.echo("note: no PDF written (install the 'pdf' extra: cairosvg)", err=True)


@main.command("setup-template")
def setup_template_cmd() -> None:
    """Print an example capture-setup YAML file (all fields optional)."""
    from .capture_setup import SETUP_TEMPLATE

    click.echo(SETUP_TEMPLATE, nl=False)


# -- calibrate ------------------------------------------------------------------------

#: (option name, setup field, type, help)
_SETUP_OPTIONS: list[tuple[str, str, Any, str]] = [
    ("--setup-id", "setup_id", str, "short name for this camera + stand combination"),
    ("--institution", "institution", str, "institution or site"),
    ("--operator", "operator", str, "who took the calibration frames"),
    ("--copy-stand", "copy_stand", str, "copy stand make/model"),
    ("--column-height-mm", "column_height_mm", float, "camera height on the column"),
    ("--working-distance-mm", "working_distance_mm", float, "lens front to specimen plane"),
    ("--camera-make", "camera_make", str, "camera make (default: from EXIF)"),
    ("--camera-model", "camera_model", str, "camera model (default: from EXIF)"),
    ("--body-serial", "body_serial", str, "camera serial (default: from EXIF)"),
    ("--lens-make", "lens_make", str, "lens make"),
    ("--lens-model", "lens_model", str, "lens model (default: from EXIF)"),
    ("--lens-serial", "lens_serial", str, "lens serial"),
    ("--focal-length-mm", "focal_length_mm", float, "focal length (default: from EXIF)"),
    ("--aperture-f", "aperture_f", float, "f-number, e.g. 8 (default: from EXIF)"),
    ("--lighting", "lighting", str, "lighting description"),
    ("--notes", "notes", str, "free-text notes"),
]


def _setup_options(func: Callable[..., Any]) -> Callable[..., Any]:
    for flag, dest, typ, text in reversed(_SETUP_OPTIONS):
        func = click.option(flag, dest, type=typ, default=None, help=f"[setup] {text}")(func)
    return click.option(
        "--setup",
        "setup_file",
        type=click.Path(exists=True, dir_okay=False, path_type=Path),
        help="[setup] YAML/JSON capture-setup file (see `gpcal setup-template`); "
        "the [setup] options override it",
    )(func)


@main.command("calibrate")
@click.argument("frames", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="calibration JSON to write",
)
@click.option(
    "--board",
    default="M",
    show_default=True,
    help="S, M or L (small, standard, large), or a board JSON file",
)
@click.option(
    "--measured-span-x-mm",
    type=float,
    help="measured print: outer edges of the corner squares along x",
)
@click.option(
    "--measured-span-y-mm",
    type=float,
    help="measured print: outer edges of the corner squares along y",
)
@_setup_options
@click.option(
    "--max-rms-px",
    type=float,
    default=0.5,
    show_default=True,
    help="accept: in-sample reprojection RMS (gate G-07)",
)
@click.option(
    "--max-holdout-rms-px",
    type=float,
    default=0.6,
    show_default=True,
    help="accept: mean leave-one-out RMS (gate G-08)",
)
@click.option(
    "--diagnostics-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="write a detection overlay per frame here",
)
@click.option("--overwrite", is_flag=True, help="replace an existing output and overlays")
@click.option(
    "--frame",
    type=click.Choice(["sensor", "upright"]),
    default="sensor",
    show_default=True,
    help="[advanced] pixel frame; see docs/03_calibrate.md",
)
@click.option(
    "--min-corners",
    type=int,
    default=20,
    show_default=True,
    help="[advanced] corners a frame needs to be used",
)
@click.option(
    "--radial",
    type=click.Choice(["2", "3"]),
    default="2",
    show_default=True,
    help="[advanced] radial distortion terms",
)
@click.option("--rational", is_flag=True, help="[advanced] rational model (wide-angle lenses)")
@click.option("--no-tangential", is_flag=True, help="[advanced] drop p1, p2")
@click.option("--fix-principal-point", is_flag=True, help="[advanced]")
@click.option("--fix-aspect-ratio", is_flag=True, help="[advanced]")
@click.option("--fix-focal-length", is_flag=True, help="[advanced] needs --sensor-width-mm")
@click.option("--sensor-width-mm", type=float, help="[advanced] seeds the focal length")
@click.option("--prune-corners", is_flag=True, help="[advanced] drop outlier corners and refit")
@click.option(
    "--allow-degenerate-geometry",
    is_flag=True,
    help="[advanced] accept a set without enough tilt (needs a fixed intrinsic)",
)
@click.option("--workers", type=int, default=1, show_default=True, help="parallel detection")
def calibrate_cmd(
    frames: Path, output: Path, board: str, setup_file: Path | None, **kw: Any
) -> None:
    """Calibrate a camera from photos of a printed ChArUco board in FRAMES/.

    Writes the calibration JSON even when a gate fails (marked "accepted": false), so the
    diagnostics can be read; such a file is refused by `check` and `undistort`.
    """
    from .boards import resolve_board_json
    from .capture_setup import CaptureSetup, SetupError
    from .geometry import BoardConfigError, load_scaled_board
    from .report import format_summary, write_json
    from .run import CalibOptions, run_calibration

    if output.exists() and not kw["overwrite"]:
        _fail(f"{output} exists; use --overwrite to replace it")
    overrides = {dest: kw.pop(dest) for _, dest, _, _ in _SETUP_OPTIONS}
    try:
        setup = CaptureSetup.from_file(setup_file) if setup_file else CaptureSetup()
        setup = setup.merged(overrides)
    except SetupError as exc:
        _fail(str(exc))
    span_x, span_y = kw.pop("measured_span_x_mm"), kw.pop("measured_span_y_mm")
    try:
        board_json = resolve_board_json(board)
        raw = json.loads(board_json.read_text(encoding="utf-8"))
        spec, scale, _raw = load_scaled_board(
            board_json,
            measured_span_x_mm=span_x,
            measured_span_x_squares=None if span_x is None else int(raw["squares_x"]),
            measured_span_y_mm=span_y,
            measured_span_y_squares=None if span_y is None else int(raw["squares_y"]),
        )
    except (KeyError, TypeError, ValueError, OSError, BoardConfigError) as exc:
        _fail(f"board {board}: {exc}")
    if scale.method == "none":
        click.echo(
            "warning: no measured spans given (--measured-span-x-mm/--measured-span-y-mm); "
            "the lens model is unaffected, but millimetre distances assume a perfect print",
            err=True,
        )
    opts = CalibOptions(
        frame="upright" if kw["frame"] == "upright" else "sensor",
        min_corners=kw["min_corners"],
        radial=int(kw["radial"]),
        rational=kw["rational"],
        tangential=not kw["no_tangential"],
        fix_principal_point=kw["fix_principal_point"],
        fix_aspect_ratio=kw["fix_aspect_ratio"],
        fix_focal_length=kw["fix_focal_length"],
        sensor_width_mm=kw["sensor_width_mm"],
        prune_corners=kw["prune_corners"],
        allow_degenerate_geometry=kw["allow_degenerate_geometry"],
        max_rms_px=kw["max_rms_px"],
        max_holdout_rms_px=kw["max_holdout_rms_px"],
        workers=kw["workers"],
        diagnostics_dir=kw["diagnostics_dir"],
        overwrite=kw["overwrite"],
        setup=setup,
        command=["gpcal", *sys.argv[1:]],
    )
    outcome = run_calibration(frames, board_json, spec, scale, opts)
    if outcome.report is not None:
        write_json(outcome.report, output)
        click.echo(format_summary(outcome.report))
        click.echo(f"written: {output}")
    if outcome.exit_code:
        _fail(outcome.message, outcome.exit_code)
    click.echo(f"ok: {outcome.message}")


# -- apply ----------------------------------------------------------------------------


def _photo_args(inputs: tuple[Path, ...]) -> list[Path]:
    from .images import list_images

    out: list[Path] = []
    for p in inputs:
        try:
            out += list_images(p) if p.is_dir() else [p]
        except FileNotFoundError as exc:
            _fail(str(exc))
    return out


def _load(calibration: Path) -> Any:
    from .apply import load_calibration
    from .undistort import CalibrationFileError

    try:
        return load_calibration(calibration)[0]
    except CalibrationFileError as exc:
        _fail(str(exc))


@main.command("check")
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--calibration", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--json", "as_json", is_flag=True, help="one JSON line per photo")
def check_cmd(inputs: tuple[Path, ...], calibration: Path, as_json: bool) -> None:
    """Check that photos match a calibration: same camera, lens, focal length, format and
    image size (exit 2 if any does not). Folders are expanded."""
    from .apply import check_photo

    model = _load(calibration)
    bad = 0
    for path in _photo_args(inputs):
        result = check_photo(path, model)
        bad += not result.ok
        if as_json:
            click.echo(json.dumps(result.to_dict(), sort_keys=True))
        else:
            click.echo(f"{'ok     ' if result.ok else 'REFUSED'} {path.name}")
            for line in result.problems:
                click.echo(f"    problem: {line}")
            for line in result.notes:
                click.echo(f"    note: {line}")
    if bad:
        _fail(f"{bad} photo(s) do not match the calibration")


@main.command("undistort")
@click.argument("inputs", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option(
    "--calibration", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--out-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
@click.option(
    "--alpha",
    type=click.FloatRange(0.0, 1.0),
    default=0.0,
    show_default=True,
    help="0 = crop to valid pixels; 1 = keep the whole field (black corners)",
)
@click.option(
    "--interpolation",
    default="lanczos4",
    show_default=True,
    type=click.Choice(["nearest", "linear", "cubic", "lanczos4"]),
)
@click.option(
    "--extension",
    default=".jpg",
    show_default=True,
    type=click.Choice([".jpg", ".tif", ".png"]),
    help="output format (.tif avoids a second JPEG compression)",
)
@click.option("--jpeg-quality", type=click.IntRange(50, 100), default=97, show_default=True)
@click.option("--overwrite", is_flag=True)
@click.option("--export-maps", is_flag=True, help="also write the remap tables (npz + yml)")
def undistort_cmd(
    inputs: tuple[Path, ...],
    calibration: Path,
    out_dir: Path,
    alpha: float,
    interpolation: str,
    extension: str,
    jpeg_quality: int,
    overwrite: bool,
    export_maps: bool,
) -> None:
    """Undistort photos with a calibration. Every photo is checked first; if any does not
    match, nothing is written (exit 2). Writes <name>_undistorted<ext> and
    undistort_manifest.json (with sha256 of every output)."""
    from .apply import undistort_photos

    _load(calibration)
    code, manifest = undistort_photos(
        _photo_args(inputs),
        calibration,
        out_dir,
        alpha=alpha,
        interpolation=interpolation,
        extension=extension,
        jpeg_quality=jpeg_quality,
        overwrite=overwrite,
        export_map_stem=(out_dir / "undistort_map") if export_maps else None,
    )
    if code:
        for c in manifest["checks"]:
            if not c["ok"]:
                click.echo(f"refused {c['file']}: {'; '.join(c['problems'])}", err=True)
        _fail(manifest.get("error", "nothing was written"), code)
    click.echo(f"undistorted {len(manifest['outputs'])} photo(s) into {out_dir}")


@main.command("selfcheck")
@click.option("--board", default="M", show_default=True, help="S, M, L or a board JSON file")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), help="write JSON here")
def selfcheck_cmd(board: str, out: Path | None) -> None:
    """Verify the install: calibrate synthetic photos of a known camera and check that it
    is recovered, and that flat-only capture plans are rejected (about 30 s)."""
    from .boards import resolve_board_json
    from .geometry import load_board_json
    from .selfcheck import run_selfcheck

    spec, _ = load_board_json(resolve_board_json(board))
    result = run_selfcheck(spec)
    for name, ok in result["checks"].items():
        click.echo(f"{'pass' if ok else 'FAIL'}  {name}")
    if out:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not result["passed"]:
        _fail("self-check failed", 1)
    click.echo("ok: self-check passed")


if __name__ == "__main__":  # pragma: no cover
    main()
