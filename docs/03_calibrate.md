# 3. Calibrate

```bash
gpcal calibrate calib_2026-12-02_stand1/ -o stand1_calibration.json \
    --board M --measured-span-x-mm 224.8 --measured-span-y-mm 174.9 \
    --setup stand1_setup.yaml
```

| Option | Meaning |
|---|---|
| `FRAMES/` | the folder of calibration photos |
| `-o FILE` | the calibration JSON to write (never overwritten without `--overwrite`) |
| `--board S\|M\|L` | which standard board is in the photos (default M), or a path to a board JSON |
| `--measured-span-x-mm`, `--measured-span-y-mm` | your measurements of the printed board ([step 1](01_print_and_mount.md#measure-the-print)) |
| `--setup FILE` | optional capture-setup file, see below |
| `--diagnostics-dir DIR` | write each photo with the detected corners drawn on it, to see what was found |

Takes a few seconds per photo. `-v` shows progress messages; `--workers 4` detects in parallel.

## Describe the setup (optional)

The calibration JSON can carry a description of the setup, so whoever uses the file later knows what it belongs to. Every field is optional.

```bash
gpcal setup-template > stand1_setup.yaml     # then edit it
```

```yaml
setup_id: gross-room-stand-1
institution: Example University Brain Bank
copy_stand: Kaiser RS 2 XA, 1 m column
column_height_mm: 620
working_distance_mm: 480
working_distance_reference: lens front
lens_make: Nikon
lens_model: AF-S Micro NIKKOR 60mm f/2.8G ED
focus_mode: manual, focused at the specimen plane, ring taped
lighting: two LED panels at 45 deg, cross-polarized
board_mounting: matte paper on 5 mm foam board
notes: annual recalibration
extra:
  room: B12
```

The same fields can be given as options, which override the file: `--setup-id`, `--institution`, `--operator`, `--copy-stand`, `--column-height-mm`, `--working-distance-mm`, `--camera-make`, `--camera-model`, `--body-serial`, `--lens-make`, `--lens-model`, `--lens-serial`, `--focal-length-mm`, `--aperture-f`, `--lighting`, `--notes`.

Camera make and model, body serial, lens model, focal length, aperture and image format are **filled in from the photos' EXIF** when you leave them empty. Each value records its source (`user` or `exif`). If a value you typed disagrees with the EXIF (say you wrote 105 mm but the EXIF says 60 mm), both are kept and a warning is raised. A misspelt field name is refused, so typos don't go unnoticed.

## Read the result

`gpcal` prints a summary and writes the JSON. This one is from the synthetic test set (small 924 × 616 px images; a real camera has larger numbers):

```
frame            sensor (924 x 616 px)
views used       11
model            opencv_brown_conrady, free: fx, fy, cx, cy, k1, k2, p1, p2
fx, fy           1544.54, 1544.62 px
cx, cy           466.08, 303.35 px (offset +4.6, -4.1)
distortion       -0.0234618, -0.0154115, 0.00141451, -0.000481594, 0
RMS reprojection 0.1290 px
held-out RMS     0.1265 px mean, 0.1951 px max
board tilt       0.1 to 28.0 deg
distance         627.7 mm mean (range 310.4 mm, print scale measured_two_axis)
frame coverage   34/36 cells (94%)
max undistortion 1.61 px at the frame corner
geometry gate    passed

warnings:
  - k2 = -0.015411 is within 2 standard deviations of zero; consider dropping it from the model
written: stand1_calibration.json
ok: all gates passed
```

| Line | What to look for |
|---|---|
| `RMS reprojection`, `held-out RMS` | how well the model fits; well under 0.5 px on a copy stand |
| `board tilt` | the range should span at least 10° (from the tilted photos) |
| `frame coverage` | the share of the image where corners were found; aim for ≥ 60 % |
| `max undistortion` | how far the corners of the image move when corrected: the size of the lens distortion |
| `warnings` | read them; most are advisory

The calibration is **accepted** only if every hard gate passes. The JSON is written either way, with `"accepted": false` and the reason when it fails, so you can see what went wrong; `gpcal check`, `gpcal undistort` and the Python API all refuse a rejected calibration.

### Gates

| Gate | Level | Requirement |
|---|---|---|
| G-01 | hard (exit 3) | ≥ 8 photos used |
| G-02a | hard (exit 4) | ≥ 3 photos with board tilt > 8° |
| G-02b | hard (exit 4) | tilt range across photos > 10° |
| G-03 | hard (exit 4) | leave-one-out focal-length spread ≤ 2 % |
| G-07 | hard (exit 3) | in-sample reprojection RMS ≤ 0.5 px (`--max-rms-px`) |
| G-08 | hard (exit 3) | mean held-out (leave-one-out) RMS ≤ 0.6 px (`--max-holdout-rms-px`) |
| G-10 | hard (exit 3) | one optical configuration (camera, serial, lens, focal length, aperture) |
| G-04 | warning | in-sample RMS ≤ 1.0 px |
| G-05 | warning | held-out RMS ≤ 1.5 × in-sample |
| G-06 | warning | corners cover ≥ 60 % of the frame |
| print scale | input (exit 2) | measured x and y scales differ by ≤ 0.2 % |

The RMS thresholds suit a DSLR or mirrorless camera on a copy stand. For a phone or a small-sensor camera you may need to relax G-07/G-08; the thresholds used are recorded in the JSON.

### Exit codes

| Code | Meaning |
|---|---|
| 0 | accepted |
| 2 | invalid input: folder, board, print, mixed formats or optics, unreadable photo, existing output |
| 3 | quality gate failed (G-01, G-07, G-08, G-10) |
| 4 | capture geometry degenerate (G-02a, G-02b, G-03): not enough tilt |

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| "only 0 usable views … different marker ids" | wrong `--board` | name the board in the photos (S, M or L, printed in its top margin) |
| few corners found in some photos | blur, glare, board partly out of frame | retake those photos; check with `--diagnostics-dir` |
| exit 4, G-02a/G-02b | board always flat | add the tilted photos (shot list 9–15) |
| exit 4, G-03 | too few or too similar tilted photos | add tilted photos at different positions |
| exit 3, G-07/G-08 high RMS | board not flat, motion, focus or zoom changed during the set, glare | remount the board, use a remote release, tape the rings, retake |
| exit 2, "mix … optical configurations" | the zoom, aperture or lens changed, or two cameras in the folder | separate the photos and calibrate each set |
| exit 2, "reprint" | x/y print scales differ > 0.2 % | reprint at 100 %, ideally on another printer, and remeasure |
| warning "distortion correction was ON" | in-camera lens correction | turn it off and retake the set |
| warning "kN is within 2 standard deviations of zero" | the lens has little distortion of that order | fine to ignore; or `--radial 2` (default) / `--no-tangential` |

## Advanced options

| Option | Use |
|---|---|
| `--frame upright` | calibrate after applying the EXIF rotation flag. Only for cameras whose rotation flag is reliable; all photos (and later all specimen photos) must share one orientation. The default `sensor` frame works for every photo the camera takes. |
| `--radial 3`, `--rational` | more distortion terms, for wide-angle lenses only |
| `--no-tangential` | drop decentring terms (p1, p2) |
| `--fix-principal-point`, `--fix-aspect-ratio`, `--fix-focal-length` (+ `--sensor-width-mm`) | constrain the fit |
| `--prune-corners` | drop outlier corners (glare, dust) and refit |
| `--allow-degenerate-geometry` | accept a flat-only set when a parameter is fixed; millimetre units are then flagged invalid |
| `--min-corners N` | corners a photo needs to be used (default 20) |

Next: [4. The calibration JSON](04_calibration_json.md) and [5. Undistort photos](05_undistort.md).
