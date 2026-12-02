# 4. The calibration JSON

`gpcal calibrate` writes one JSON file per camera setup. It is the hand-off to any other software: this repository's `gpcal undistort`, `gross_neuropathology`, or your own code. The full JSON Schema is [`calibration.schema.json`](calibration.schema.json).

## What a reader needs

| Key | Meaning |
|---|---|
| `schema` | `"charuco_calib/calibration/3"` |
| `accepted` | `true` only if every hard gate passed. **Never use a file with `false`.** |
| `image_frame` | `"sensor"` (default): pixel coordinates as stored, ignoring the EXIF rotation flag. `"upright"`: after applying the EXIF rotation; the orientation is in `upright_orientation`. |
| `source_format` | `"rgb"` (JPEG/TIFF/PNG from the camera) or `"raw"` (demosaiced camera raw). Apply only to photos of the same kind. |
| `camera.camera_matrix` | OpenCV 3 × 3 matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]`, pixels |
| `camera.distortion_coefficients` | OpenCV order `[k1, k2, p1, p2, k3]` (8 values for the rational model) |
| `camera.image_size` | `[width, height]` in pixels, in `image_frame` |
| `capture.optics_configurations` | `[camera model, body serial, lens, focal length mm, f-number]` of the calibration photos; photos to correct should match |

## Provenance and description

| Key | Contents |
|---|---|
| `capture_setup` | the optional setup description: copy stand, working distance, column height, camera/lens make, model and serial, focal length, aperture, focus, lighting, board mounting, notes, `extra`. `sources` says whether each value came from the `user` or the `exif`; `conflicts` lists disagreements. |
| `camera_settings` | camera settings seen in the EXIF (exposure program, white balance; Nikon focus mode, Active D-Lighting, Picture Control, vignette and distortion control). Recorded only. |
| `board` | which board (`board_id`, `name`), its file and sha256, the measured print scale, the printed geometry |
| `capture` | photos used and rejected, their sha256, per-photo EXIF |
| `diagnostics` | per-photo reprojection error and pose, coverage, distortion profile, leave-one-out results, geometry gate |
| `gates`, `warnings` | every gate with its threshold and observed value; advisory warnings |
| `tool`, `created_utc`, `command`, `environment` | software versions and the exact command |
| `scale.units_valid` | `false` only if the geometry gate was overridden; the lens model is still usable, millimetre poses are not |

New optional keys may be added in later versions without changing `schema`. Removing or renaming a key a reader needs changes the schema version.

## Using it without this package

The file is plain OpenCV data. In Python:

```python
import json
import cv2
import numpy as np

cal = json.load(open("stand1_calibration.json"))
assert cal["accepted"], cal.get("rejected_reason")
K = np.array(cal["camera"]["camera_matrix"])
dist = np.array(cal["camera"]["distortion_coefficients"])
width, height = cal["camera"]["image_size"]

# "sensor" frame: read pixels as stored, WITHOUT applying the EXIF rotation flag.
img = cv2.imread("specimen.jpg", cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
assert (img.shape[1], img.shape[0]) == (width, height), "different image size or rotation"

new_K, roi = cv2.getOptimalNewCameraMatrix(K, dist, (width, height), 0)  # alpha 0: crop to valid
corrected = cv2.undistort(img, K, dist, None, new_K)
```

Things that commonly go wrong:

- **Rotation.** Most image viewers and libraries (Pillow's `ImageOps.exif_transpose`, OpenCV's default `imread`) rotate photos by the EXIF flag. For a `sensor`-frame calibration, read the pixels unrotated, correct them, then rotate if you need to. `gpcal undistort` keeps the EXIF rotation flag on its output, so viewers still show it upright.
- **Resized or cropped photos.** The model is for the full image size it was made at. Scale `fx, fy, cx, cy` by the resize factor if you must, or better, correct the originals first.
- **RAW vs JPEG.** A raw file demosaiced by your software usually has a slightly different size and crop from the camera's JPEG. Calibrate in the format you will correct.

In MATLAB, ImageJ/Fiji or other tools, use the same matrix and coefficients with their OpenCV-convention ("Brown–Conrady", radial k1 k2 k3 and tangential p1 p2) camera model.

## Using it with this package

```python
from charuco_calib import load_calibration, undistort_image

model = load_calibration("stand1_calibration.json")   # refuses accepted=false
corrected = undistort_image("specimen.jpg", model)     # BGR numpy array, sensor frame
```

For checks and batch output with provenance, use the command line: [5. Undistort photos](05_undistort.md).
