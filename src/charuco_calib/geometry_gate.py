# Provenance: nirschl-lab/autoradiography_image@01a6a49e2ffc src/charuco_calib/geometry_gate.py, via
# nirschl-lab/gross_neuropathology@c1fece7 src/gross_np/calib/geometry_gate.py. Local changes: UPSTREAM.md.
"""Hard gate on capture geometry.

A copy stand photographed straight down produces views that all share one board
orientation. Zhang's method draws two intrinsic constraints from the
orthonormality of each view's rotation columns, so views that share a rotation
share their constraints and the five intrinsics stay underdetermined. Translating
the board in its own plane, or raising and lowering it, changes only the
translation and does not help. Tilting the board does.

``the ARG calibration design notes`` §2.2 measured this: with translation-only or
in-plane-roll-only capture sets the recovered ``fx`` was wrong by +977 % and
+5468 % while the in-sample reprojection RMS was the *lowest* of the three
conditions. RMS cannot see the failure. Two observables can:

* board tilt spread across the set (§4 D8, §11 G-02), and
* the spread of ``fx`` across leave-one-out refits (§11 G-03).

This module turns both into a hard gate. A failing set is rejected (exit code 4),
not warned about, unless ``--allow-degenerate-geometry`` is given together with
``--fix-focal-length`` or ``--fix-principal-point`` -- a deliberate, recorded
choice that produces a usable undistortion map and explicitly invalid
extrinsics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Board tilt (deg, angle between board normal and optical axis) above which a
#: view counts as "tilted" for identifiability. ARG design notes §4 D8 / §11 G-02.
TILT_MIN_DEG = 8.0

#: Minimum number of tilted views. ARG design notes §4 D8.
MIN_TILTED_VIEWS = 3

#: Minimum span between the least and most tilted view. ARG design notes §4 D8.
TILT_RANGE_MIN_DEG = 10.0

#: Ceiling on the leave-one-out ``fx`` spread, expressed as a fraction of the
#: fitted ``fx``. ARG design notes §11 G-03 left the number to be set in P5 from the
#: §2.2 conditions. Measured by ``scripts/charuco_selfcheck.py`` at the AC-2
#: reference (2064 px, supersample 3, 11 views):
#:   condition C (good, tilted) ..... fx_spread_fraction = 0.00059
#:   condition A (translation only) .. fx_spread_fraction = 0.129
#:   condition B (in-plane roll only)  fx_spread_fraction = 0.316
#: 2 % sits ~33x above the good case and ~6x below the worst degenerate case.
FX_SPREAD_MAX_FRACTION = 0.02

#: Exit code the CLI returns for a failed geometry gate. ARG design notes §6.3.
DEGENERATE_EXIT_CODE = 4


@dataclass(frozen=True)
class GateResult:
    """One checked condition, for the structured ``gates[]`` report list."""

    id: str
    level: str  # "hard" | "soft"
    passed: bool
    observed: Any
    threshold: Any
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "level": self.level,
            "passed": self.passed,
            "observed": self.observed,
            "threshold": self.threshold,
            "message": self.message,
        }


@dataclass(frozen=True)
class GeometryGate:
    """Outcome of :func:`evaluate_geometry`."""

    results: list[GateResult]
    #: True when at least one hard geometry check failed.
    degenerate: bool
    #: True when ``--allow-degenerate-geometry`` plus a fixed intrinsic let the
    #: pipeline proceed despite ``degenerate``.
    overridden: bool

    @property
    def passed(self) -> bool:
        """Whether the pipeline may proceed."""
        return not self.degenerate or self.overridden

    @property
    def units_invalid(self) -> bool:
        """Whether the extrinsics (and any mm measurement) must be marked invalid."""
        return self.degenerate

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else DEGENERATE_EXIT_CODE

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "geometry_degenerate": self.degenerate,
            "overridden": self.overridden,
            "units_invalid": self.units_invalid,
            "thresholds": {
                "tilt_min_deg": TILT_MIN_DEG,
                "min_tilted_views": MIN_TILTED_VIEWS,
                "tilt_range_min_deg": TILT_RANGE_MIN_DEG,
                "fx_spread_max_fraction": FX_SPREAD_MAX_FRACTION,
            },
            "checks": [r.to_dict() for r in self.results],
        }

    def failure_summary(self) -> str:
        """One-line reason string for the CLI, empty when the gate passed."""
        failed = [r for r in self.results if r.level == "hard" and not r.passed]
        if not failed:
            return ""
        return "; ".join(r.message for r in failed)


def evaluate_geometry(
    pose: dict[str, Any],
    holdout: dict[str, Any] | None = None,
    *,
    fx_reference: float | None = None,
    allow_degenerate: bool = False,
    focal_or_pp_fixed: bool = False,
) -> GeometryGate:
    """Check a capture set's geometry against the hard identifiability gate.

    ``pose`` is the dict from :func:`charuco_calib.calibrate.pose_diagnostics`.
    ``holdout`` is the dict from :func:`charuco_calib.calibrate.leave_one_out`,
    used for the G-03 ``fx``-spread check; pass ``None`` to skip that check
    (for example when there are too few views for leave-one-out).

    ``allow_degenerate`` only has an effect together with ``focal_or_pp_fixed``:
    the combination lets a degenerate set through with ``overridden=True`` and
    ``units_invalid=True``.
    """
    results: list[GateResult] = []

    views = pose.get("views", [])
    tilts = [float(v["tilt_deg"]) for v in views]
    n_tilted = sum(1 for t in tilts if t > TILT_MIN_DEG)
    tilt_range = (max(tilts) - min(tilts)) if tilts else 0.0

    n_tilted_ok = n_tilted >= MIN_TILTED_VIEWS
    results.append(
        GateResult(
            id="G-02a",
            level="hard",
            passed=n_tilted_ok,
            observed=n_tilted,
            threshold=MIN_TILTED_VIEWS,
            message=(
                f"{n_tilted} view(s) have board tilt > {TILT_MIN_DEG:g} deg "
                f"(need >= {MIN_TILTED_VIEWS})."
                + (
                    ""
                    if n_tilted_ok
                    else " Tilt the board on wedges or shims to separate focal "
                    "length from object distance (ARG design notes sec 2); the camera "
                    "can stay fixed."
                )
            ),
        )
    )
    range_ok = tilt_range > TILT_RANGE_MIN_DEG
    results.append(
        GateResult(
            id="G-02b",
            level="hard",
            passed=range_ok,
            observed=round(tilt_range, 3),
            threshold=TILT_RANGE_MIN_DEG,
            message=(
                f"board tilt spans {tilt_range:.1f} deg across the set "
                f"(need > {TILT_RANGE_MIN_DEG:g} deg)."
                + (
                    ""
                    if range_ok
                    else " K and D co-adapt; the intrinsics are not supported by the capture set."
                )
            ),
        )
    )

    if holdout is not None and holdout.get("fx_spread_px") is not None:
        spread_px = float(holdout["fx_spread_px"])
        ref = float(fx_reference) if fx_reference else None
        fraction = spread_px / ref if ref else None
        passed = fraction is None or fraction <= FX_SPREAD_MAX_FRACTION
        results.append(
            GateResult(
                id="G-03",
                level="hard",
                passed=passed,
                observed={
                    "fx_spread_px": round(spread_px, 3),
                    "fx_spread_fraction": None if fraction is None else round(fraction, 6),
                },
                threshold=FX_SPREAD_MAX_FRACTION,
                message=(
                    f"fx moves by {spread_px:.1f} px across leave-one-out refits"
                    + (f" ({fraction:.2%} of fx)" if fraction is not None else "")
                    + f" (ceiling {FX_SPREAD_MAX_FRACTION:.0%} of fx)."
                    + (
                        ""
                        if passed
                        else " The views are too few or too similar for the free parameters."
                    )
                ),
            )
        )

    degenerate = any(r.level == "hard" and not r.passed for r in results)
    overridden = degenerate and allow_degenerate and focal_or_pp_fixed
    return GeometryGate(results=results, degenerate=degenerate, overridden=overridden)
