# Changelog

## 0.1.0 (unreleased)

First release as a standalone repository. See [UPSTREAM.md](UPSTREAM.md) for what changed from the `gross_neuropathology` copy.

- Three standard ChArUco boards (S, M, L) as PDF, SVG and JSON.
- `gpcal calibrate | check | undistort | boards | make-board | setup-template | selfcheck`.
- Optional capture-setup metadata embedded in the calibration JSON; camera settings recorded, not enforced.
- Calibration JSON schema `charuco_calib/calibration/3` with a JSON Schema file.
