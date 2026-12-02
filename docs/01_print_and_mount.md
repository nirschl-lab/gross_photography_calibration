# 1. Print and mount the board

A calibration is only as good as the board's flatness and print accuracy. This takes about 30 minutes once, and the board then lasts for years if stored flat.

## Choose the board

Measure the width of the area your camera sees at the working distance (the long edge of the photo). Pick the board that is about 40–70 % of that width:

| Field-of-view width | Board | Paper |
|---|---|---|
| 200–330 mm | **S** (135 × 105 mm) | Letter or A4 |
| 320–560 mm | **M** (225 × 175 mm) | Letter or A4, landscape |
| 550–950 mm | **L** (385 × 245 mm) | Tabloid/Ledger or A3, landscape |

`gpcal boards` prints the same table. If your field is between two ranges, take the larger board.

## Print

1. Open `boards/charuco_<S|M|L>_….pdf`.
2. Print at **100 % / "Actual size"**. Turn **off** "Fit to page", "Shrink oversized pages" and any borderless or "auto scale" options.
3. Use **matte** paper (heavy, 120 g/m² or more) on a **laser printer** if you can. Glossy paper creates glare across the markers; inkjet paper can cockle when wet with ink. A print shop can print board L on matte poster paper or directly onto foam board (ask for "no scaling").
4. Black should be solid and edges sharp. Reprint if there is banding, toner skips or smearing.

## Measure the print

Printers are rarely exact. Measuring the print lets `gpcal` correct the scale and reject a print stretched differently in x and y.

1. With a calliper (S, M) or a steel rule read to 0.5 mm (L), measure across the **outer edges of the black corner squares**:
   - **x**: along the long side (the row of 9 or 11 squares).
   - **y**: along the short side (the column of 7 squares).
2. The design values are printed in the bottom margin of the board:

   | Board | x | y |
   |---|---|---|
   | S | 135.00 mm | 105.00 mm |
   | M | 225.00 mm | 175.00 mm |
   | L | 385.00 mm | 245.00 mm |

3. Write both numbers on the back of the board with the date. You enter them in every calibration (`--measured-span-x-mm`, `--measured-span-y-mm`).
4. If the x and y scales differ by more than 0.2 % (for board M, a difference of about 0.4 mm after scaling), `gpcal calibrate` refuses the print: reprint it, ideally on another printer.

A uniformly scaled print (for example 99.6 % on both axes) is fine once measured. The lens model does not depend on the print scale at all; the scale only sets the millimetre units of the board pose.

## Mount

The board must be **flat to well under 1 mm**. Paper alone curls and is not acceptable.

- Mount on a rigid, flat backing: 5 mm foam board, aluminium composite panel (e.g. Dibond), or glass/acrylic.
- Use spray adhesive or a dry-mount sheet, working from one edge to avoid bubbles. Do not stretch the paper.
- Leave the white margin visible: the detector needs the quiet zone around the squares.
- Optionally laminate with a **matte** film; never glossy.
- Store flat, away from moisture. Check flatness against a straight edge before each use, and remount or reprint if the board is warped, stained or creased.

In a gross room, keep the board out of the splash zone, or put it in a clear matte sleeve. Do not clean it with solvents that lift toner.

Next: [2. Take the calibration photos](02_capture_protocol.md).
