# Gross photography calibration

Camera calibration and lens-distortion correction for gross pathology photography, using a printed ChArUco board.

You print a standard board, photograph it about 16 times on your copy stand, and run one command. The result is a **calibration JSON** for that camera + lens + focus setting. Use it to correct specimen photos (`gpcal undistort`), or pass it to other software: it is plain OpenCV camera data.

Developed for brain-slab photography in neuropathology. The method works for any camera, any brand, on any copy stand.

## What is here

| | |
|---|---|
| [`boards/`](boards/) | three standard boards, ready to print (PDF/SVG) |
| [`docs/01_print_and_mount.md`](docs/01_print_and_mount.md) | choose, print, measure and mount a board |
| [`docs/02_capture_protocol.md`](docs/02_capture_protocol.md) | camera settings and the 16-photo shot list |
| [`docs/03_calibrate.md`](docs/03_calibrate.md) | run the calibration, read the result, troubleshoot |
| [`docs/04_calibration_json.md`](docs/04_calibration_json.md) | the calibration file, and how other code reads it |
| [`docs/05_undistort.md`](docs/05_undistort.md) | check and correct specimen photos |
| [`examples/setup_example.yaml`](examples/setup_example.yaml) | optional description of your copy stand, camera and lens |

## Install

Python 3.11 or newer.

```bash
pip install "gross-photography-calibration @ git+https://github.com/nirschl-lab/gross_photography_calibration"
```

For camera raw files (NEF, DNG, CR2, ARW, ...) add the `raw` extra: `pip install "gross-photography-calibration[raw] @ git+…"`. Check the install (about 10 s):

```bash
gpcal selfcheck
```

## Quick start

**1. Pick and print a board.** Pick the board that is about 40–70 % of the width your camera sees:

| Board | Board size | Field of view | Paper (print at 100 %) |
|---|---|---|---|
| **S** small | 135 × 105 mm | 200–330 mm | Letter / A4 |
| **M** standard | 225 × 175 mm | 320–560 mm | Letter / A4 landscape |
| **L** large | 385 × 245 mm | 550–950 mm | Tabloid / A3 landscape |

Print the PDF from [`boards/`](boards/) at **100 % ("Actual size")** on matte paper and mount it flat on foam board. Measure the printed board across the outer edges of the black corner squares, along x (long side) and y (short side). [Details](docs/01_print_and_mount.md).

**2. Photograph it** with the camera set exactly as for specimens: manual focus at the specimen plane, zoom and focus taped, in-camera distortion correction off, stabilization off. Take 16 photos, moving the board around the frame (centre, corners, edges), turning it 90°, and **tilting it 15–25°** in at least 4 photos. The camera never moves. [Shot list](docs/02_capture_protocol.md).

**3. Calibrate.** Put the photos in a folder by themselves:

```bash
gpcal calibrate calib_photos/ -o stand1_calibration.json --board M \
    --measured-span-x-mm 224.8 --measured-span-y-mm 174.9 \
    --copy-stand "Kaiser RS 2 XA" --working-distance-mm 480 --setup-id stand1
```

Camera, lens, serial number, focal length and aperture are read from EXIF. You can add more with `--setup setup.yaml` (`gpcal setup-template` writes one to fill in). Exit code 0 means accepted. [Details, gates and troubleshooting](docs/03_calibrate.md).

**4. Correct specimen photos:**

```bash
gpcal check specimens/ --calibration stand1_calibration.json
gpcal undistort specimens/ --calibration stand1_calibration.json --out-dir specimens_undistorted/
```

Every photo is checked against the calibration first (same camera, lens, focal length, format and size). If any does not match, nothing is written. [Details](docs/05_undistort.md).

## Use the calibration in other code

```python
from charuco_calib import load_calibration, undistort_image

model = load_calibration("stand1_calibration.json")   # refuses a rejected calibration
corrected = undistort_image("specimen.jpg", model)     # BGR numpy array
```

Or without this package: `camera.camera_matrix` and `camera.distortion_coefficients` are standard OpenCV values, in the sensor's pixel frame (read photos without applying the EXIF rotation). See [docs/04](docs/04_calibration_json.md).

## Commands

| Command | Does |
|---|---|
| `gpcal boards` | list the standard boards |
| `gpcal make-board` | regenerate board files, or make a custom board |
| `gpcal setup-template` | print a capture-setup YAML to fill in |
| `gpcal calibrate FRAMES/ -o FILE` | calibrate (exit 0 ok, 2 invalid input, 3 quality gate, 4 too little tilt) |
| `gpcal check PHOTOS --calibration FILE` | check photos match a calibration |
| `gpcal undistort PHOTOS --calibration FILE --out-dir DIR` | correct photos, with a manifest |
| `gpcal selfcheck` | verify the install on synthetic ground truth |

`gpcal COMMAND --help` lists every option.

## How it works

Detection and fitting use OpenCV's ChArUco detector and `calibrateCamera` with a Brown–Conrady model (k1, k2, p1, p2 by default). Beyond a plain OpenCV fit, `gpcal`:

- refuses **flat-only** capture sets, which cannot separate focal length from distance (geometry gate), and cross-validates by leaving out one photo at a time
- measures the **print scale on both axes** and refuses a print stretched differently in x and y
- works in the **sensor pixel frame**, so the EXIF rotation flag, unreliable when the camera points down, cannot corrupt the model
- records the camera, lens, settings, photos (sha256) and software versions with the result, and **refuses to apply** a calibration to photos from another camera, lens, focal length, format or size

The code descends from `nirschl-lab/autoradiography_image` by way of `nirschl-lab/gross_neuropathology`; see [UPSTREAM.md](UPSTREAM.md). This repository is now the canonical home of the calibration code.

## Development

```bash
pip install -e ".[test,dev,pdf]"
pytest
ruff check src tests && mypy
```

## License

MIT. See [LICENSE](LICENSE). If you use this in published work, please cite it ([CITATION.cff](CITATION.cff)).
