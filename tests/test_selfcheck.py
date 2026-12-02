"""Synthetic ground truth (plan M3 gate: "synthetic intrinsics recovered").

Port of ARG tests/charuco_calib/test_selfcheck.py on this repo's 9 x 7 board, plus a
two-axis print-scale case.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from charuco_calib.selfcheck import TRUE_DISTORTION, render_for, run_condition, true_camera

SIZE = (924, 616)
SUPERSAMPLE = 2


@pytest.fixture(scope="module")
def setup(spec):
    return spec, render_for(spec, SIZE[0], SUPERSAMPLE), true_camera(*SIZE), TRUE_DISTORTION.copy()


def test_condition_c_recovers_camera_and_passes_gate(setup) -> None:
    spec, render, k, d = setup
    rec = run_condition("C", spec, render, k, d, SIZE, supersample=SUPERSAMPLE)
    assert "error" not in rec, rec
    assert rec["geometry_gate"]["passed"] is True
    assert rec["focal_relative_error"] < 5e-3
    assert rec["principal_point_error_px"] < 5.0
    assert rec["undistortion_map_agreement_px"]["rms_px"] < 0.5
    assert rec["rms_reprojection_px"] < 0.5  # M3 gate value, on synthetic data
    assert rec["holdout_rms_px_mean"] < 0.6


@pytest.mark.parametrize("condition", ["A", "B"])
def test_degenerate_capture_plans_are_rejected(setup, condition) -> None:
    spec, render, k, d = setup
    rec = run_condition(condition, spec, render, k, d, SIZE, supersample=SUPERSAMPLE)
    assert "error" not in rec, rec
    assert rec["geometry_gate"]["passed"] is False
    assert rec["geometry_gate"]["geometry_degenerate"] is True


def test_two_axis_print_scale_is_used(setup) -> None:
    """A board printed 0.15% taller than wide: modelling y_over_x fits better and
    recovers the working distance in true millimetres."""
    spec, _, k, d = setup
    printed = replace(spec, y_over_x=1.0015)
    render = render_for(printed, SIZE[0], SUPERSAMPLE)
    right = run_condition("C", printed, render, k, d, SIZE, supersample=SUPERSAMPLE)
    wrong = run_condition(
        "C", printed, render, k, d, SIZE, supersample=SUPERSAMPLE, detect_spec=spec
    )
    assert right["rms_reprojection_px"] < wrong["rms_reprojection_px"]
    assert np.isfinite(right["distance_mm_mean"])
