"""The standard board suite: three ChArUco boards for small, standard and large fields of view.

All three use ``DICT_5X5_100`` with **disjoint marker ids**, so a photo of one board never
yields corners for another: passing the wrong ``--board`` gives "no usable views" rather
than a wrong calibration. Every board has odd square counts, so all four corner squares
are black and the print scale can be measured across the outer edges on both axes.

Board **M** is the same board as ``gross_neuropathology``'s ``charuco_9x7_25mm`` (same
geometry and ids 0-30), so calibrations made with either are interchangeable.

Choose the board whose width is roughly 40-70 % of the field-of-view width when it lies
flat: large enough for many corners per frame, small enough to move to the corners of
the frame and to tilt without leaving it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .geometry import BoardConfigError, BoardSpec

DICTIONARY = "DICT_5X5_100"


@dataclass(frozen=True)
class StandardBoard:
    board_id: str  # S, M or L
    name: str
    squares_x: int
    squares_y: int
    square_mm: float
    marker_mm: float
    margin_mm: float
    first_id: int
    fov_width_mm: tuple[int, int]  # recommended field-of-view width (long edge of the photo)
    paper: str  # smallest common paper it prints on at 100 %
    use: str

    @property
    def spec(self) -> BoardSpec:
        n = (self.squares_x * self.squares_y) // 2
        return BoardSpec(
            squares_x=self.squares_x,
            squares_y=self.squares_y,
            square_mm=self.square_mm,
            marker_mm=self.marker_mm,
            dictionary=DICTIONARY,
            ids=tuple(range(self.first_id, self.first_id + n)),
            margin_mm=self.margin_mm,
        )

    @property
    def stem(self) -> str:
        return f"charuco_{self.board_id}_{self.squares_x}x{self.squares_y}_{self.square_mm:g}mm"


STANDARD_BOARDS: dict[str, StandardBoard] = {
    b.board_id: b
    for b in (
        StandardBoard(
            "S",
            "small",
            9,
            7,
            15.0,
            11.0,
            7.5,
            69,
            (200, 330),
            "Letter or A4 (either orientation)",
            "close-up work: tissue blocks, small specimens, single slab close-ups",
        ),
        StandardBoard(
            "M",
            "standard",
            9,
            7,
            25.0,
            18.0,
            12.5,
            0,
            (320, 560),
            "Letter or A4, landscape",
            "most gross photography: brain slabs, organ slices, single organs",
        ),
        StandardBoard(
            "L",
            "large",
            11,
            7,
            35.0,
            25.0,
            12.5,
            31,
            (550, 950),
            "Tabloid/Ledger (11 x 17 in) or A3, landscape",
            "wide fields: whole brains, full slab series, large organs or en bloc resections",
        ),
    )
}

_ALIASES = {b.name: b.board_id for b in STANDARD_BOARDS.values()}


def boards_dir() -> Path:
    """Folder holding the board SVG/JSON/PDF files (installed package or source checkout)."""
    packaged = Path(__file__).resolve().parent / "boards"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[2] / "boards"


def get_standard(key: str) -> StandardBoard:
    k = key.strip()
    board_id = _ALIASES.get(k.lower(), k.upper())
    if board_id not in STANDARD_BOARDS:
        raise BoardConfigError(
            f"unknown board {key!r}; choose S, M or L (small, standard, large) or give a "
            "board JSON file"
        )
    return STANDARD_BOARDS[board_id]


def resolve_board_json(board: str) -> Path:
    """A standard board name (S/M/L, small/standard/large) or a path to a board JSON."""
    path = Path(board)
    if path.suffix.lower() == ".json":
        if not path.is_file():
            raise BoardConfigError(f"board file {board} does not exist")
        return path
    std = get_standard(board)
    path = boards_dir() / f"{std.stem}.json"
    if not path.is_file():
        raise BoardConfigError(f"standard board file {path} is missing; run `gpcal make-board`")
    return path
