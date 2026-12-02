# Provenance

This repository is the **canonical home** of the ChArUco calibration code for gross photography. Fixes go here first; other repositories should depend on this package (pinned to a release tag) rather than keep copies.

## Lineage

1. `nirschl-lab/autoradiography_image` (ARG) at `01a6a49e2ffcb96af5bfa5410122ce0255de4c39`, `src/charuco_calib/`: detection, calibration, geometry gate, leave-one-out validation, synthetic ground truth, undistortion. Transferred here with the approval of its developer.
2. `nirschl-lab/gross_neuropathology` at `c1fece7`, `src/gross_np/calib/`: two-axis print scale, raw (NEF) loading, the board maker, acceptance gates, atomic writes and output preflight, ports of the ARG calibration, undistort and self-check scripts. That copy's `UPSTREAM.md` lists its changes to the ARG files.
3. This repository (`charuco_calib` 0.1.0).

Each source file starts with a provenance header naming the file it came from.

## Changes made here (relative to gross_neuropathology `src/gross_np/calib/`)

| Area | Change |
|---|---|
| Package | renamed `gross_np.calib` to `charuco_calib`; links to the rest of `gross_np` removed (`hashing` → `_io.py`; `ANISOTROPY_LIMIT` defined in `geometry.py`) |
| Rigs and camera settings | `rigs.py`, `settings.py` and `configs/rigs.yaml` removed. Camera settings are recorded and summarized (`camera_settings`) with advisory warnings (in-camera distortion correction, autofocus, settings changing between frames), never enforced, so any camera brand works. `--rig` and `--allow-settings-mismatch` are gone. |
| Capture setup | new `capture_setup.py`: an optional description (copy stand, working distance, camera/lens make, model and serial, ...) from a YAML/JSON file or options, filled from EXIF where empty, with per-field source and conflicts |
| Boards | new `boards.py`: three standard boards S, M, L with disjoint marker ids. M is the gross_neuropathology board unchanged. `board_maker.py` labels each board and writes a PDF. |
| Acceptance gates | `M3-RMS` and `M3-HOLDOUT` renamed `G-07` and `G-08`; thresholds configurable (`--max-rms-px`, `--max-holdout-rms-px`, defaults unchanged at 0.5 and 0.6 px) |
| Report | schema `charuco_calib/calibration/3`: adds `tool`, `capture_setup`, `camera_settings`, `board.board_id`; drops `rig`, `settings_check`, `settings_overridden`, `upstream_schema`; `board.source_json` is the file name, not a local path; key order puts `accepted` and `camera` first. Undistort manifest schema `charuco_calib/undistort_manifest/1`. |
| Raw files | DNG, CR2, CR3, ARW, RAF, ORF, RW2, PEF, SRW accepted through rawpy (NEF and DNG tested); EXIF reading no longer fails on formats Pillow cannot open |
| CLI | `gnp calib run|check`, `gnp undistort` → `gpcal calibrate|check|undistort`, plus `boards`, `make-board`, `setup-template`, `selfcheck` |
| API | `charuco_calib.load_calibration`, `charuco_calib.undistort_image` |
| Comments | internal plan references (D11, M3, review notes) removed |

The numerical core (`detect.py`, `calibrate.py`, `geometry_gate.py`, `optics.py`, `undistort.py`, `synth.py`, `pipeline.py`) is unchanged apart from headers, comments and one typing-only rewrite in `calibrate.distortion_profile`.

## Compatibility with gross_neuropathology

- Board M is the same as gross_neuropathology's `charuco_9x7_25mm`, so photo sets and calibrations carry over.
- gross_neuropathology reads a calibration's `camera.*`, `image_frame`, `source_format`, `upright_orientation`, `capture.optics_configurations`, `accepted`, `gates`, `diagnostics.geometry_gate` and `scale.units_valid`; all are unchanged. Its `rig` block is optional there and absent here, so its settings check is skipped for files made here.
