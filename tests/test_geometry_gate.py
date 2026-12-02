# Provenance (plan D1): copied from nirschl-lab/autoradiography_image@01a6a49e2ffc
# tests/charuco_calib/test_geometry_gate.py; upstream sha256 fee2cd1862f373d8.
"""The hard degeneracy gate (ULTRAPLAN sec 4 D8, AC-4).

Fast: these drive ``evaluate_geometry`` with synthetic pose / hold-out dicts of
the shape produced by ``calibrate.pose_diagnostics`` / ``calibrate.leave_one_out``.
"""

from __future__ import annotations

from charuco_calib.geometry_gate import DEGENERATE_EXIT_CODE, evaluate_geometry


def _pose(tilts):
    return {
        "views": [{"file": f"v{i}.jpg", "tilt_deg": t} for i, t in enumerate(tilts)],
        "tilt_deg_min": min(tilts),
        "tilt_deg_max": max(tilts),
    }


def test_tilted_set_passes():
    pose = _pose([2.0, 13.0, 18.0, 22.0, 27.0, 4.0])
    holdout = {"fx_spread_px": 3.0}
    gate = evaluate_geometry(pose, holdout, fx_reference=2300.0)
    assert gate.passed
    assert not gate.degenerate
    assert not gate.units_invalid
    assert gate.exit_code == 0


def test_flat_translation_only_set_is_rejected():
    """AC-4: a set with no tilt diversity is rejected, not warned about."""
    pose = _pose([0.4, 0.6, 0.3, 0.5, 0.7, 0.2])
    gate = evaluate_geometry(pose, {"fx_spread_px": 4000.0}, fx_reference=2300.0)
    assert not gate.passed
    assert gate.degenerate
    assert gate.exit_code == DEGENERATE_EXIT_CODE
    failed = {r.id for r in gate.results if not r.passed}
    assert "G-02a" in failed and "G-02b" in failed


def test_in_plane_roll_only_still_rejected():
    """ULTRAPLAN sec 2.3(2): roll is not a substitute for tilt; fx spread blows up."""
    pose = _pose([0.5, 0.5, 0.6, 0.4, 0.5, 0.5])
    gate = evaluate_geometry(pose, {"fx_spread_px": 125000.0}, fx_reference=2300.0)
    assert not gate.passed
    assert "G-03" in {r.id for r in gate.results if not r.passed}


def test_override_requires_a_fixed_intrinsic():
    pose = _pose([0.5, 0.5, 0.6, 0.4, 0.5, 0.5])
    holdout = {"fx_spread_px": 9000.0}
    # allow_degenerate alone does nothing
    gate = evaluate_geometry(pose, holdout, fx_reference=2300.0, allow_degenerate=True)
    assert not gate.passed and not gate.overridden

    # with a fixed intrinsic it proceeds but marks units invalid
    gate = evaluate_geometry(
        pose,
        holdout,
        fx_reference=2300.0,
        allow_degenerate=True,
        focal_or_pp_fixed=True,
    )
    assert gate.passed
    assert gate.overridden
    assert gate.units_invalid
    assert gate.exit_code == 0


def test_borderline_tilt_counts_use_strict_inequality():
    # exactly at the 8 deg threshold does not count as tilted
    pose = _pose([8.0, 8.0, 8.0, 8.0, 8.0, 8.0])
    gate = evaluate_geometry(pose, None, fx_reference=2300.0)
    assert not gate.passed
