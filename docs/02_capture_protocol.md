# 2. Take the calibration photos

The calibration learns your camera + lens + focus setting from about 16 photos of the board. Taking them takes about 10 minutes.

**The rule:** the camera stays exactly as it is for specimen photography. Only the **board** moves.

## Before you start: lock the camera

Set the camera exactly as you photograph specimens, then do not touch it until the set is done.

| Setting | Use | Why |
|---|---|---|
| Lens, zoom | as for specimens; **tape the zoom ring** | focal length changes the model |
| Column height / working distance | as for specimens | |
| Focus | **manual**, focused on the specimen plane; tape the focus ring | focusing changes the focal length slightly |
| Aperture | as for specimens; f/8–f/11 is typical | keeps tilted board sharp |
| Image size / quality | as for specimens (e.g. Large JPEG Fine, or RAW) | one calibration per image size and per format |
| In-camera lens corrections | **off**: distortion correction (Nikon "Auto distortion control", Canon "Distortion correction", Sony "Lens Comp.: Distortion", etc.), and digital lens optimizer | otherwise you calibrate already-corrected pixels |
| Image stabilization (lens or body) | **off** on a copy stand | moves the optical centre between shots |
| Exposure, white balance | manual, as for specimens | not used by the calibration, but recorded |

`gpcal` does not enforce camera settings, but it reads them from EXIF where the camera records them and **warns** if, for example, in-camera distortion correction or autofocus was on.

Use a remote release or the self-timer so the camera does not move.

## Lighting

- Even, diffuse light with **no glare** on the board. Tilted boards catch reflections: check each tilted shot on the camera screen.
- Your usual specimen lighting is fine. Cross-polarization helps if you see glare.

## The shot list (16 photos)

Place the board on the stage where specimens sit. "Edge raised" means lifting that edge of the board on a wedge, block or book so the board is tilted **15–25°** (a block about one third of the board's short side under one edge gives about 20°). The whole board, including its white margin, should stay inside the frame in every photo.

| # | Board position in the frame | Tilt | Rotation (in plane) |
|---|---|---|---|
| 1 | centre | flat | straight, long side along the photo's long side |
| 2 | centre | flat | turned 90° |
| 3 | top-left corner | flat | straight |
| 4 | top-right corner | flat | straight |
| 5 | bottom-left corner | flat | straight |
| 6 | bottom-right corner | flat | straight |
| 7 | left edge, middle | flat | turned 90° |
| 8 | right edge, middle | flat | turned 90° |
| 9 | centre | **top edge raised** 15–25° | straight |
| 10 | centre | **bottom edge raised** 15–25° | straight |
| 11 | centre | **left edge raised** 15–25° | straight |
| 12 | centre | **right edge raised** 15–25° | straight |
| 13 | toward top-left | one corner raised (tilted on both axes) | turned about 30° |
| 14 | toward bottom-right | the opposite corner raised | turned about 30° the other way |
| 15 | toward top-right or bottom-left | an edge raised 15–25° | straight |
| 16 | centre | flat, resting where specimens lie | straight (reference pose at the working plane) |

In the corner and edge positions, push the board as far into the corner as you can while keeping it whole in the frame: the edges of the image are where lens distortion is strongest, so they need corners.

### Minimums and what they mean

| Requirement | Why | If missed |
|---|---|---|
| ≥ 12 photos taken, ≥ 8 usable | a stable fit with cross-validation | exit 3 (gate G-01) |
| ≥ 3 photos with tilt > 8°, tilt range > 10° | flat-only sets cannot separate focal length from distance | exit 4 (gates G-02a/b) |
| focal length stable when any one photo is left out (≤ 2 %) | the set is not dominated by one photo | exit 4 (gate G-03) |
| corners cover ≥ 60 % of the frame | distortion at the edges is measured, not guessed | warning (G-06) |
| sharp, no glare, ≥ 20 corners found per photo | detection accuracy | photo skipped, listed in the report |

**Distances.** On a copy stand the working distance is fixed; the tilted shots supply the depth variation the calibration needs. Don't raise the camera or refocus. If you photograph specimens at more than one column height or focus setting, make **one calibration per setting**.

**Orientation of the camera.** Leave the camera as it is mounted for specimens. `gpcal` works in the sensor's pixel frame by default and ignores the EXIF rotation flag, which is unreliable when a camera points straight down. See [3. Calibrate](03_calibrate.md) for the `--frame` option.

## Copy the photos

Put the calibration photos, **and nothing else**, in one folder, straight from the card (no editing, cropping, resizing or export). JPEG and RAW go in separate folders and give separate calibrations.

```
calib_2026-12-02_stand1/
  DSC_0101.JPG
  DSC_0102.JPG
  ...
```

## When to recalibrate

Make a new calibration whenever any of these changes: camera body, lens, zoom, focus setting, column height (if you refocus), image size or format, or in-camera corrections. Also after the stand or camera is knocked, after lens servicing, and as routine QC (for example every 6 months). Keep each set of photos with its `calibration.json`.

Next: [3. Calibrate](03_calibrate.md).
