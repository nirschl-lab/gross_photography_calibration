# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/synth.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/synth.py. Local changes: UPSTREAM.md.
"""Synthetic ChArUco views with known intrinsics, for end-to-end validation.

Real calibration images have no ground truth, so the only way to show that the
pipeline recovers the right numbers is to render views from a camera whose
parameters are known exactly and check what comes back.

The renderer inverts the imaging model rather than approximating it: for every
output pixel the distorted coordinate is undistorted to a normalised ray, that
ray is intersected with the board plane through the plane-induced homography,
and the resulting board coordinate is sampled from a high-resolution rendering
of the target. The forward distortion model is therefore applied exactly as
OpenCV defines it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import BoardSpec


@dataclass(frozen=True)
class RenderedBoard:
    """A high-resolution orthographic rendering of the printed target."""

    image: np.ndarray
    px_per_mm: float
    margin_mm: float


def render_board(spec: BoardSpec, px_per_mm: float = 8.0, margin_mm: float = 15.0) -> RenderedBoard:
    """Render the target flat, with a white quiet zone around the active area."""
    width = round(spec.board_width_mm * px_per_mm)
    height = round(spec.squares_y * spec.square_mm * px_per_mm)
    active = spec.build().generateImage((width, height), marginSize=0, borderBits=1)
    if spec.y_over_x != 1.0:  # two-axis print scale: stretch y (gross_neuropathology)
        active = cv2.resize(
            active, (width, round(spec.board_height_mm * px_per_mm)), interpolation=cv2.INTER_AREA
        )
    pad = round(margin_mm * px_per_mm)
    image = cv2.copyMakeBorder(active, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return RenderedBoard(image=image, px_per_mm=px_per_mm, margin_mm=margin_mm)


def pose_for_framing(
    spec: BoardSpec,
    camera_matrix: np.ndarray,
    image_size: tuple[int, int],
    *,
    tilt_deg: float = 0.0,
    tilt_axis_deg: float = 0.0,
    roll_deg: float = 0.0,
    fill: float = 0.75,
    offset_fraction: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Board pose that fills a chosen fraction of the frame at a chosen tilt."""
    width, height = image_size
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    distance = max(
        fx * spec.board_width_mm / (fill * width),
        fy * spec.board_height_mm / (fill * height),
    )
    axis = np.radians(tilt_axis_deg)
    tilt = np.radians(tilt_deg)
    rotation_tilt, _ = cv2.Rodrigues(np.array([np.cos(axis) * tilt, np.sin(axis) * tilt, 0.0]))
    rotation_roll, _ = cv2.Rodrigues(np.array([0.0, 0.0, np.radians(roll_deg)]))
    rotation = rotation_tilt @ rotation_roll

    centre_board = np.array([spec.board_width_mm / 2.0, spec.board_height_mm / 2.0, 0.0])
    centre_camera = np.array(
        [
            offset_fraction[0] * distance * width / fx,
            offset_fraction[1] * distance * height / fy,
            distance,
        ]
    )
    tvec = centre_camera - rotation @ centre_board
    rvec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    return rvec.reshape(3, 1), tvec.reshape(3, 1)


def synthesize_view(
    board_render: RenderedBoard,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    image_size: tuple[int, int],
    *,
    background: int = 40,
    supersample: int = 3,
) -> np.ndarray:
    """Render one distorted view of the board.

    The view is rendered ``supersample`` times larger and then reduced with area
    averaging. ``cv2.remap`` has no area-averaging mode, so sampling a minified
    checkerboard directly aliases the edges and biases the very corner positions
    the detector is meant to recover; that bias would otherwise be attributed to
    the calibration under test.
    """
    if supersample < 1:
        raise ValueError(f"supersample must be >= 1; got {supersample}")
    width, height = image_size
    big_w, big_h = width * supersample, height * supersample

    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3))
    plane = np.column_stack(
        [rotation[:, 0], rotation[:, 1], np.asarray(tvec, dtype=np.float64).reshape(3)]
    ).astype(np.float64)
    inverse = np.linalg.inv(plane)
    scale = board_render.px_per_mm
    pad = board_render.margin_mm

    # Row bands keep peak memory independent of the supersampling factor.
    band = max(1, int(4_000_000 // max(big_w, 1)))
    accumulator = np.empty((height, width), dtype=np.uint8)
    for start in range(0, big_h, band * supersample):
        stop = min(start + band * supersample, big_h)
        rows = np.arange(start, stop, dtype=np.float64)
        grid_x, grid_y = np.meshgrid(np.arange(big_w, dtype=np.float64), rows)
        grid_x = (grid_x + 0.5) / supersample - 0.5
        grid_y = (grid_y + 0.5) / supersample - 0.5
        pixels = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2)
        normalized = cv2.undistortPoints(pixels, camera_matrix, dist_coeffs).reshape(-1, 2)
        rays = np.column_stack([normalized, np.ones(len(normalized))])
        board_h = rays @ inverse.T
        with np.errstate(divide="ignore", invalid="ignore"):
            board_xy = board_h[:, :2] / board_h[:, 2:3]
        shape = (stop - start, big_w)
        map_x = ((board_xy[:, 0] + pad) * scale).astype(np.float32).reshape(shape)
        map_y = ((board_xy[:, 1] + pad) * scale).astype(np.float32).reshape(shape)
        behind = (board_h[:, 2] <= 0).reshape(shape)
        map_x[behind] = -1.0
        map_y[behind] = -1.0
        strip = cv2.remap(
            board_render.image,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=background,
        )
        if supersample > 1:
            strip = cv2.resize(
                strip,
                (width, (stop - start) // supersample),
                interpolation=cv2.INTER_AREA,
            )
        accumulator[start // supersample : stop // supersample] = strip
    return accumulator


def _build_poses(
    spec: BoardSpec,
    camera_matrix: np.ndarray,
    image_size: tuple[int, int],
    plan: list[tuple[float, float, float, float, tuple[float, float]]],
) -> list[tuple[np.ndarray, np.ndarray]]:
    return [
        pose_for_framing(
            spec,
            camera_matrix,
            image_size,
            tilt_deg=tilt,
            tilt_axis_deg=axis,
            roll_deg=roll,
            fill=fill,
            offset_fraction=offset,
        )
        for tilt, axis, roll, fill, offset in plan
    ]


def translation_only_pose_set(
    spec: BoardSpec, camera_matrix: np.ndarray, image_size: tuple[int, int]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """ARG design notes sec 2.2 condition A: one board orientation, translated only.

    Degenerate for intrinsic calibration. The geometry gate must reject this.
    """
    offsets = [
        (0.00, 0.00),
        (-0.22, -0.14),
        (0.22, -0.14),
        (-0.22, 0.16),
        (0.22, 0.16),
        (0.00, -0.18),
        (0.00, 0.18),
        (-0.24, 0.00),
        (0.24, 0.00),
        (-0.12, -0.08),
        (0.12, 0.08),
    ]
    return _build_poses(
        spec,
        camera_matrix,
        image_size,
        [(0.0, 0.0, 0.0, 0.70, off) for off in offsets],
    )


def roll_only_pose_set(
    spec: BoardSpec, camera_matrix: np.ndarray, image_size: tuple[int, int]
) -> list[tuple[np.ndarray, np.ndarray]]:
    """ARG design notes sec 2.2 condition B: one board orientation plus in-plane roll.

    Still degenerate -- roll is not a substitute for tilt. The gate must reject.
    """
    rolls = [0.0, 8.0, 17.0, 26.0, 35.0, 44.0, 53.0, 62.0, 71.0, 80.0, 89.0]
    offsets = [
        (0.00, 0.00),
        (-0.18, -0.10),
        (0.18, -0.10),
        (-0.18, 0.12),
        (0.18, 0.12),
        (0.00, -0.14),
        (0.00, 0.14),
        (-0.20, 0.00),
        (0.20, 0.00),
        (-0.10, -0.06),
        (0.10, 0.06),
    ]
    return _build_poses(
        spec,
        camera_matrix,
        image_size,
        [(0.0, 0.0, roll, 0.70, off) for roll, off in zip(rolls, offsets, strict=True)],
    )


def default_pose_set(
    spec: BoardSpec,
    camera_matrix: np.ndarray,
    image_size: tuple[int, int],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """A capture plan that exercises tilt, roll, distance and frame position.

    ARG design notes sec 2.2 condition C. This is the geometry a copy-stand set should
    approximate: the board seen at several tilts and rolls, at two distances, and
    placed near each edge of the frame as well as at the centre.
    """
    plan = [
        # tilt_deg, tilt_axis_deg, roll_deg, fill, (dx, dy)
        (0.0, 0.0, 0.0, 0.80, (0.00, 0.00)),
        (0.0, 0.0, 90.0, 0.55, (0.00, 0.00)),
        (18.0, 0.0, 0.0, 0.75, (-0.18, -0.10)),
        (18.0, 90.0, 0.0, 0.75, (0.18, -0.10)),
        (18.0, 180.0, 15.0, 0.75, (-0.18, 0.12)),
        (18.0, 270.0, -15.0, 0.75, (0.18, 0.12)),
        (28.0, 45.0, 30.0, 0.65, (0.00, -0.16)),
        (28.0, 225.0, -30.0, 0.65, (0.00, 0.16)),
        (12.0, 135.0, 5.0, 0.85, (-0.10, 0.00)),
        (12.0, 315.0, -5.0, 0.85, (0.10, 0.00)),
        (22.0, 60.0, 45.0, 0.60, (0.00, 0.00)),
    ]
    return _build_poses(spec, camera_matrix, image_size, plan)


#: ARG design notes sec 2.2 conditions, keyed for scripts/charuco_selfcheck.py.
POSE_SETS = {
    "A": translation_only_pose_set,
    "B": roll_only_pose_set,
    "C": default_pose_set,
}
