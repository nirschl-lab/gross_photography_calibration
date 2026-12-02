# Provenance (plan D1): copied from nirschl-lab/autoradiography_image@01a6a49e2ffc
# tests/charuco_calib/test_undistort.py; upstream sha256 f40ac06e57349fa6.
"""Undistortion and map export (ULTRAPLAN sec 8 P6, tests T-25/T-26/T-27/T-29)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from charuco_calib.undistort import (
    CalibrationFileError,
    CameraModel,
    apply_maps,
    build_maps,
    check_image_size,
    export_maps,
    undistort_points,
)

WIDTH, HEIGHT = 1104, 736
K = np.array(
    [
        [1845.0, 0.0, (WIDTH - 1) / 2.0 + 4.0],
        [0.0, 1845.0, (HEIGHT - 1) / 2.0 - 3.0],
        [0.0, 0.0, 1.0],
    ]
)
# Deliberately larger than a 60 mm macro so the alpha border behaviour (T-26) is
# a real, measurable effect rather than sub-pixel.
D = np.array([-0.14, 0.045, 6.0e-4, -4.0e-4, 0.0])


@pytest.fixture()
def model(tmp_path):
    path = tmp_path / "calib.json"
    path.write_text(
        json.dumps(
            {
                "camera": {
                    "camera_matrix": K.tolist(),
                    "distortion_coefficients": D.tolist(),
                    "image_size": [WIDTH, HEIGHT],
                },
                "image_frame": "sensor",
            }
        )
    )
    return CameraModel.from_json(path)


def test_round_trip_points_recover_ideal_projection(model):
    """AC-9 / T-25: distorted pixel -> undistorted pixel matches the ideal
    pinhole projection of the same board points to < 0.2 px RMS."""
    rng = np.random.default_rng(0)
    ideal = np.column_stack(
        [
            rng.uniform(WIDTH * 0.1, WIDTH * 0.9, 400),
            rng.uniform(HEIGHT * 0.1, HEIGHT * 0.9, 400),
        ]
    )
    # forward-distort the ideal points through the model
    xy = (ideal - K[:2, 2]) / np.array([K[0, 0], K[1, 1]])
    r2 = (xy**2).sum(axis=1)
    k1, k2, p1, p2, k3 = D
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    x, y = xy[:, 0], xy[:, 1]
    x_d = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x**2)
    y_d = y * radial + p1 * (r2 + 2 * y**2) + 2 * p2 * x * y
    distorted = np.column_stack([x_d, y_d]) * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]

    recovered = undistort_points(distorted, model)
    rms = float(np.sqrt(np.mean(np.sum((recovered - ideal) ** 2, axis=1))))
    assert rms < 0.2


def test_alpha_zero_has_no_black_border_and_alpha_one_keeps_field(model):
    """T-26."""
    checker = np.indices((HEIGHT, WIDTH)).sum(axis=0) % 2
    image = (checker * 200 + 30).astype(np.uint8)

    maps0 = build_maps(model, alpha=0.0)
    out0 = apply_maps(image, maps0, interpolation="linear")
    assert (out0 == 0).mean() < 0.001  # alpha=0: every output pixel is valid source

    maps1 = build_maps(model, alpha=1.0)
    out1 = apply_maps(image, maps1, interpolation="linear")
    assert (out1 == 0).mean() > 0.01  # alpha=1: keeps the full field, black corners appear
    # alpha=1 zooms out relative to alpha=0
    assert maps1.new_camera_matrix[0, 0] < maps0.new_camera_matrix[0, 0]


def test_size_mismatch_raises_named_error(model):
    """T-27: a wrong-size image aborts with both sizes in the message."""
    wrong = np.zeros((HEIGHT // 2, WIDTH // 2, 3), np.uint8)
    with pytest.raises(CalibrationFileError) as excinfo:
        check_image_size(wrong, model, __import__("pathlib").Path("wrong.jpg"))
    msg = str(excinfo.value)
    assert f"{WIDTH // 2}x{HEIGHT // 2}" in msg and f"{WIDTH}x{HEIGHT}" in msg


def test_not_a_calibration_file(tmp_path):
    path = tmp_path / "nope.json"
    path.write_text(json.dumps({"hello": "world"}))
    with pytest.raises(CalibrationFileError):
        CameraModel.from_json(path)


def test_exported_map_reloads_and_reproduces_apply(model, tmp_path):
    """T-29: the .npz export remap reproduces apply_maps exactly; the .yml recipe
    rebuilds a bit-identical map."""
    maps = build_maps(model, alpha=0.0)
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    reference = apply_maps(image, maps, interpolation="linear")

    written = export_maps(tmp_path / "map", maps, model)
    names = {p.suffix for p in written}
    assert names == {".npz", ".yml"}

    npz = np.load(tmp_path / "map.npz")
    via_npz = cv2.remap(
        image,
        npz["map_x"],
        npz["map_y"],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    assert np.array_equal(via_npz, reference)

    fs = cv2.FileStorage(str(tmp_path / "map.yml"), cv2.FILE_STORAGE_READ)
    new_k = fs.getNode("new_camera_matrix").mat()
    fs.release()
    map_x, map_y = cv2.initUndistortRectifyMap(
        model.camera_matrix, model.dist_coeffs, None, new_k, (WIDTH, HEIGHT), cv2.CV_32FC1
    )
    np.testing.assert_array_equal(map_x, maps.map_x)
    np.testing.assert_array_equal(map_y, maps.map_y)
