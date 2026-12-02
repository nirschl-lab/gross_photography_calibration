# 5. Check and undistort photos

## Check

```bash
gpcal check specimens/ --calibration stand1_calibration.json
```

Each photo (folders are expanded) is compared with the calibration:

- the same **camera model, body serial, lens and focal length** (from EXIF); a different f-number is only noted
- the same **format** (camera JPEG/TIFF vs raw)
- the same **image size** in the calibration's frame (from the decoded image, not EXIF tags, which go stale after a resize)
- for an `upright`-frame calibration, the same **EXIF orientation**

```
ok      DSC_0412.JPG
REFUSED DSC_0413.JPG
    problem: optics: focal length (mm) is 105.0 but the calibration is for 60.0
```

Exit 2 if any photo does not match. Camera settings (exposure, white balance and so on) are **not** checked. `--json` prints one JSON line per photo.

## Undistort

```bash
gpcal undistort specimens/ --calibration stand1_calibration.json --out-dir specimens_undistorted/
```

1. Every photo is checked first. If any fails, **nothing is written** (exit 2).
2. Each photo is corrected and written as `<name>_undistorted.jpg`, with the original EXIF copied, the image size updated, and a note in the image description naming the calibration's sha256.
3. `undistort_manifest.json` records the calibration file and sha256, the settings, the new camera matrix, and the sha256 of every output. It is written last, so it exists only for a complete set.

Existing outputs are never replaced without `--overwrite`.

| Option | Default | Meaning |
|---|---|---|
| `--alpha` | `0` | `0`: crop slightly so every output pixel is real image data. `1`: keep the whole field, with black curved borders at the corners. Values in between compromise. |
| `--extension` | `.jpg` | `.tif` or `.png` avoid a second JPEG compression (recommended for measurement) |
| `--jpeg-quality` | `97` | |
| `--interpolation` | `lanczos4` | `cubic`, `linear` or `nearest` |
| `--export-maps` | off | also write the pixel remap tables (`undistort_map.npz`, `undistort_map.yml`) for other software |

The outputs have the same pixel size as the inputs. Because of `--alpha 0`, the corrected image is very slightly magnified compared with the original; measure in the corrected images with a scale from the same corrected images (for example a ruler or the board photographed and corrected the same way), not from the originals.

## Python

```python
from charuco_calib import load_calibration, undistort_image

model = load_calibration("stand1_calibration.json")
corrected = undistort_image("specimen.jpg", model, alpha=0.0)   # BGR numpy array
```

`undistort_image` does not run the optics checks; call `gpcal check` first, or use `charuco_calib.apply.check_photo`.
