"""`gpcal calibrate|check|undistort` end to end on synthetic frames with EXIF.

Adapted from gross_neuropathology tests/calib/test_calib_cli.py; the rig/settings
enforcement tests are replaced by tests that settings are recorded, never enforced.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from charuco_calib.cli import main
from charuco_calib.selfcheck import TRUE_DISTORTION, render_for, synthetic_views, true_camera
from tests.conftest import write_frame

ROOT = Path(__file__).resolve().parents[1]
SIZE = (924, 616)
SPANS = ["--measured-span-x-mm", "225.0", "--measured-span-y-mm", "175.0"]


def _write_set(folder: Path, spec, condition: str, **exif) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    render = render_for(spec, SIZE[0], 2)
    views = synthetic_views(
        condition, spec, render, true_camera(*SIZE), TRUE_DISTORTION, SIZE, supersample=2
    )
    for i, view in enumerate(views):
        write_frame(folder / f"DSC_{i:04d}.JPG", view, **exif)
    return folder


def _run(*args: str):
    return CliRunner().invoke(main, list(args))


@pytest.fixture(scope="module")
def good_set(tmp_path_factory, spec) -> Path:
    return _write_set(tmp_path_factory.mktemp("calib") / "C", spec, "C")


@pytest.fixture(scope="module")
def calibration(good_set, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("out") / "calibration.json"
    r = _run(
        "calibrate",
        str(good_set),
        "-o",
        str(out),
        *SPANS,
        "--copy-stand",
        "Kaiser RS 2 XA",
        "--working-distance-mm",
        "480",
        "--setup-id",
        "test-stand",
    )
    assert r.exit_code == 0, r.output
    return out


def test_calibration_report(calibration) -> None:
    rep = json.loads(calibration.read_text())
    assert rep["schema"] == "charuco_calib/calibration/3" and rep["accepted"] is True
    assert rep["source_format"] == "rgb" and rep["image_frame"] == "sensor"
    assert rep["board"]["board_id"] == "M"
    assert rep["board"]["print_scale"]["method"] == "measured_two_axis"
    gates = {g["id"]: g["passed"] for g in rep["gates"]}
    assert gates["G-07"] and gates["G-08"] and gates["G-02a"] and gates["G-02b"]
    fx = rep["camera"]["camera_matrix"][0][0]
    assert abs(fx - true_camera(*SIZE)[0, 0]) / fx < 5e-3
    # the first keys are the ones a downstream reader needs
    assert list(rep)[:7] == [
        "schema",
        "accepted",
        "tool",
        "created_utc",
        "image_frame",
        "source_format",
        "camera",
    ]


def test_setup_is_embedded_and_filled_from_exif(calibration) -> None:
    setup = json.loads(calibration.read_text())["capture_setup"]
    assert setup["copy_stand"] == "Kaiser RS 2 XA" and setup["working_distance_mm"] == 480.0
    assert setup["sources"]["copy_stand"] == "user"
    assert setup["camera_model"] == "NIKON D850" and setup["sources"]["camera_model"] == "exif"
    assert setup["lens_model"] == "60mm f/2.8" and setup["focal_length_mm"] == 60.0
    assert setup["aperture_f"] == 8.0 and setup["image_format"] == "jpeg"
    assert setup["conflicts"] == []


def test_report_matches_the_json_schema(calibration) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "docs" / "calibration.schema.json").read_text())
    jsonschema.validate(json.loads(calibration.read_text()), schema)


def test_setup_file_conflict_is_a_warning_not_a_refusal(tmp_path, good_set) -> None:
    setup = tmp_path / "setup.yaml"
    setup.write_text("setup_id: s1\nfocal_length_mm: 105\nextra:\n  room: B12\n")
    out = tmp_path / "c.json"
    r = _run(
        "calibrate",
        str(good_set),
        "-o",
        str(out),
        "--setup",
        str(setup),
        "--operator",
        "JN",
        *SPANS,
    )
    assert r.exit_code == 0, r.output
    rep = json.loads(out.read_text())
    s = rep["capture_setup"]
    assert s["operator"] == "JN" and s["extra"] == {"room": "B12"}
    assert s["conflicts"] == [{"field": "focal_length_mm", "user": 105.0, "exif": 60.0}]
    assert any("focal_length_mm" in w for w in rep["warnings"])


def test_unknown_setup_field_exits_2(tmp_path, good_set) -> None:
    setup = tmp_path / "setup.yaml"
    setup.write_text("copystand: typo\n")
    r = _run("calibrate", str(good_set), "-o", str(tmp_path / "c.json"), "--setup", str(setup))
    assert r.exit_code == 2 and "unknown field" in r.output


def test_setup_template_is_valid_and_matches_example(tmp_path) -> None:
    import yaml

    from charuco_calib.capture_setup import CaptureSetup

    r = _run("setup-template")
    assert r.output == (ROOT / "examples" / "setup_example.yaml").read_text()
    CaptureSetup.from_mapping(yaml.safe_load(r.output))


def test_camera_settings_are_recorded_not_enforced(tmp_path, good_set) -> None:
    """Any brand: in-camera distortion correction ON is a warning, not a refusal."""
    from PIL import Image

    folder = tmp_path / "dc"
    folder.mkdir()
    for p in sorted(good_set.iterdir()):
        write_frame(
            folder / p.name, np.array(Image.open(p).convert("L")), distortion=1, focus="AF-S"
        )
    out = tmp_path / "c.json"
    r = _run("calibrate", str(folder), "-o", str(out), *SPANS)
    assert r.exit_code == 0, r.output
    rep = json.loads(out.read_text())
    assert rep["camera_settings"]["values_seen"]["distortion_control"] == ["on"]
    assert any("distortion correction was ON" in w for w in rep["warnings"])
    assert any("autofocus" in w for w in rep["warnings"])


def test_other_brand_without_makernote(tmp_path, good_set) -> None:
    from PIL import Image

    folder = tmp_path / "canon"
    folder.mkdir()
    for p in sorted(good_set.iterdir()):
        write_frame(
            folder / p.name,
            np.array(Image.open(p).convert("L")),
            make="Canon",
            model="Canon EOS R5",
            makernote=False,
        )
    out = tmp_path / "c.json"
    assert _run("calibrate", str(folder), "-o", str(out), *SPANS).exit_code == 0
    assert json.loads(out.read_text())["capture_setup"]["camera_model"] == "Canon EOS R5"


def test_degenerate_set_exits_4(tmp_path, spec) -> None:
    folder = _write_set(tmp_path / "A", spec, "A")
    r = _run("calibrate", str(folder), "-o", str(tmp_path / "a.json"))
    assert r.exit_code == 4, r.output
    rep = json.loads((tmp_path / "a.json").read_text())
    assert rep["accepted"] is False
    assert rep["diagnostics"]["geometry_gate"]["geometry_degenerate"]


def test_quality_threshold_is_configurable_and_exits_3(tmp_path, good_set) -> None:
    out = tmp_path / "q.json"
    r = _run("calibrate", str(good_set), "-o", str(out), "--max-rms-px", "0.0001", *SPANS)
    assert r.exit_code == 3 and "G-07" in r.output
    gate = next(g for g in json.loads(out.read_text())["gates"] if g["id"] == "G-07")
    assert gate["threshold"] == 0.0001


def test_wrong_board_explains_itself(tmp_path, good_set) -> None:
    r = _run("calibrate", str(good_set), "-o", str(tmp_path / "w.json"), "--board", "L")
    assert r.exit_code == 2 and "different marker ids" in r.output


def test_anisotropic_print_exits_2(tmp_path, good_set) -> None:
    r = _run(
        "calibrate",
        str(good_set),
        "-o",
        str(tmp_path / "c.json"),
        "--measured-span-x-mm",
        "225.0",
        "--measured-span-y-mm",
        "174.4",
    )
    assert r.exit_code == 2 and "reprint" in r.output


def test_check_and_undistort(tmp_path, good_set, calibration) -> None:
    r = _run("check", str(good_set), "--calibration", str(calibration))
    assert r.exit_code == 0, r.output
    out = tmp_path / "undistorted"
    args = [
        "undistort",
        str(good_set / "DSC_0000.JPG"),
        "--calibration",
        str(calibration),
        "--out-dir",
        str(out),
    ]
    r = _run(*args, "--export-maps")
    assert r.exit_code == 0, r.output
    manifest = json.loads((out / "undistort_manifest.json").read_text())
    assert manifest["schema"] == "charuco_calib/undistort_manifest/1"
    assert manifest["outputs"][0]["output"] == "DSC_0000_undistorted.jpg"
    assert (out / "undistort_map.npz").exists()
    assert _run(*args).exit_code == 2  # never overwrite without --overwrite


def test_check_refuses_other_camera_and_size(tmp_path, calibration) -> None:
    other = write_frame(tmp_path / "x.jpg", np.full((616, 924), 128, np.uint8), model="NIKON Z 7")
    small = write_frame(tmp_path / "y.jpg", np.full((300, 400), 128, np.uint8))
    r = _run("check", str(other), str(small), "--calibration", str(calibration), "--json")
    assert r.exit_code == 2
    lines = [json.loads(x) for x in r.output.splitlines() if x.startswith("{")]
    assert any(p.startswith("optics: camera model") for p in lines[0]["problems"])
    assert any(p.startswith("size:") for p in lines[1]["problems"])


def test_settings_differences_do_not_block_check(tmp_path, calibration) -> None:
    photo = write_frame(
        tmp_path / "v.jpg", np.full((616, 924), 128, np.uint8), vignette=3, program=3
    )
    assert _run("check", str(photo), "--calibration", str(calibration)).exit_code == 0


def test_rejected_calibration_is_refused(tmp_path, spec, good_set) -> None:
    folder = _write_set(tmp_path / "A", spec, "A")
    rejected = tmp_path / "rejected.json"
    assert _run("calibrate", str(folder), "-o", str(rejected)).exit_code == 4
    out = tmp_path / "u"
    r = _run(
        "undistort",
        str(good_set / "DSC_0000.JPG"),
        "--calibration",
        str(rejected),
        "--out-dir",
        str(out),
    )
    assert r.exit_code == 2 and "rejected calibration" in r.output
    assert not out.exists()
    r = _run("check", str(good_set), "--calibration", str(rejected))
    assert r.exit_code == 2 and "rejected calibration" in r.output


def test_rejection_judged_from_gates_without_accepted_field(calibration) -> None:
    from charuco_calib.apply import rejection_reasons

    rep = json.loads(calibration.read_text())
    rep.pop("accepted")
    assert rejection_reasons(rep) == []
    rep["gates"].append({"id": "G-07", "level": "hard", "passed": False, "message": "x"})
    assert rejection_reasons(rep) == ["hard gate G-07 failed: x"]
    rep["gates"][-1] = {"id": "G-02a", "level": "hard", "passed": False, "message": "flat"}
    assert rejection_reasons(rep)
    rep["diagnostics"]["geometry_gate"]["overridden"] = True
    assert rejection_reasons(rep) == []


def test_refuses_existing_output(tmp_path, good_set) -> None:
    target = tmp_path / "existing.json"
    target.write_text("previous")
    r = _run("calibrate", str(good_set), "-o", str(target))
    assert r.exit_code == 2 and "--overwrite" in r.output
    assert target.read_text() == "previous"


def test_undistort_preflights_every_destination(tmp_path, good_set, calibration) -> None:
    photos = [str(good_set / "DSC_0000.JPG"), str(good_set / "DSC_0001.JPG")]
    out = tmp_path / "u"
    out.mkdir()
    (out / "DSC_0001_undistorted.jpg").write_bytes(b"old")
    r = _run("undistort", *photos, "--calibration", str(calibration), "--out-dir", str(out))
    assert r.exit_code == 2
    assert not (out / "DSC_0000_undistorted.jpg").exists()
    assert (out / "DSC_0001_undistorted.jpg").read_bytes() == b"old"


def test_upright_frame_checks(tmp_path) -> None:
    import piexif

    from charuco_calib.apply import check_photo
    from charuco_calib.undistort import CameraModel

    k = true_camera(*SIZE)
    path = tmp_path / "calib.json"
    path.write_text(
        json.dumps(
            {
                "camera": {
                    "camera_matrix": k.tolist(),
                    "distortion_coefficients": [0, 0, 0, 0, 0],
                    "image_size": [SIZE[1], SIZE[0]],
                },
                "image_frame": "upright",
                "upright_orientation": 6,
            }
        )
    )
    model = CameraModel.from_json(path)

    def frame(name: str, orientation: int | None) -> Path:
        p = write_frame(tmp_path / name, np.full((SIZE[1], SIZE[0]), 128, np.uint8))
        if orientation:
            exif = piexif.load(str(p))
            exif["0th"][piexif.ImageIFD.Orientation] = orientation
            piexif.insert(piexif.dump(exif), str(p))
        return p

    assert not [p for p in check_photo(frame("r6.jpg", 6), model).problems if p.startswith("size")]
    assert [p for p in check_photo(frame("up.jpg", None), model).problems if p.startswith("size")]
    problems = check_photo(frame("r8.jpg", 8), model).problems
    assert any(p.startswith("orientation: EXIF orientation 8") for p in problems), problems


def test_upright_calibration_needs_one_orientation(tmp_path, good_set) -> None:
    import piexif

    frames = tmp_path / "frames"
    shutil.copytree(good_set, frames)
    first = sorted(frames.glob("*.JPG"))[0]
    exif = piexif.load(str(first))
    exif["0th"][piexif.ImageIFD.Orientation] = 3
    piexif.insert(piexif.dump(exif), str(first))
    r = _run("calibrate", str(frames), "-o", str(tmp_path / "c.json"), "--frame", "upright")
    assert r.exit_code == 2 and "mix EXIF orientations" in r.output, r.output


def test_preflight_uses_decoded_size_not_stale_exif(tmp_path, calibration) -> None:
    import piexif

    from charuco_calib.apply import check_photo, load_calibration

    model, _ = load_calibration(calibration)
    small = write_frame(tmp_path / "resized.jpg", np.full((300, 400), 128, np.uint8))
    exif = piexif.load(str(small))
    exif["Exif"][piexif.ExifIFD.PixelXDimension] = SIZE[0]
    exif["Exif"][piexif.ExifIFD.PixelYDimension] = SIZE[1]
    piexif.insert(piexif.dump(exif), str(small))
    assert any(p.startswith("size: 400x300") for p in check_photo(small, model).problems)


def test_undecodable_photo_leaves_no_outputs(tmp_path, good_set, calibration, monkeypatch) -> None:
    import charuco_calib.apply as apply_mod

    real = apply_mod.load_image

    def flaky(path, **kw):
        if Path(path).name == "DSC_0001.JPG":
            raise OSError(f"could not decode image: {path}")
        return real(path, **kw)

    monkeypatch.setattr(apply_mod, "load_image", flaky)
    photos = [str(good_set / "DSC_0000.JPG"), str(good_set / "DSC_0001.JPG")]
    out = tmp_path / "u"
    r = _run("undistort", *photos, "--calibration", str(calibration), "--out-dir", str(out))
    assert r.exit_code == 2 and "DSC_0001.JPG cannot be decoded" in r.output, r.output
    assert list(out.iterdir()) == []


def test_malformed_inputs_exit_2(tmp_path, good_set, calibration) -> None:
    bad = tmp_path / "calibration.json"
    bad.write_text('{"camera": {')
    photo = str(good_set / "DSC_0000.JPG")
    for args in (
        ["undistort", photo, "--calibration", str(bad), "--out-dir", str(tmp_path / "u")],
        ["check", photo, "--calibration", str(bad)],
    ):
        r = _run(*args)
        assert r.exit_code == 2 and "not readable as JSON" in r.output, (args, r.output)
    board = tmp_path / "board.json"
    board.write_text('{"squares_x": ')
    r = _run("calibrate", str(good_set), "--board", str(board), "-o", str(tmp_path / "c.json"))
    assert r.exit_code == 2 and "error:" in r.output
    r = _run(
        "undistort",
        photo,
        "--calibration",
        str(calibration),
        "--out-dir",
        str(tmp_path / "u"),
        "--alpha",
        "1.5",
    )
    assert r.exit_code == 2


def test_unreadable_calibration_frame_exits_2(tmp_path, good_set) -> None:
    frames = tmp_path / "frames"
    shutil.copytree(good_set, frames)
    (frames / "DSC_9999.JPG").write_bytes(b"not a jpeg")
    r = _run("calibrate", str(frames), "-o", str(tmp_path / "c.json"))
    assert r.exit_code == 2 and "DSC_9999.JPG" in r.output and "cannot be read" in r.output


def test_diagnostic_overlays_are_not_replaced_without_overwrite(tmp_path, good_set) -> None:
    diag = tmp_path / "diag"
    diag.mkdir()
    (diag / "DSC_0000_detected.jpg").write_bytes(b"old")
    args = [
        "calibrate",
        str(good_set),
        "-o",
        str(tmp_path / "c.json"),
        "--diagnostics-dir",
        str(diag),
    ]
    r = _run(*args)
    assert r.exit_code == 2 and "DSC_0000_detected.jpg" in r.output, r.output
    assert _run(*args, "--overwrite").exit_code == 0
    assert (diag / "DSC_0000_detected.jpg").read_bytes() != b"old"


def test_calibration_report_is_written_atomically(tmp_path, monkeypatch) -> None:
    import charuco_calib._io as io_mod
    from charuco_calib.report import write_json

    target = tmp_path / "calibration.json"
    target.write_text('{"old": true}')

    def fail(path, text):
        raise OSError("disk full")

    monkeypatch.setattr(io_mod, "atomic_write_text", fail)
    with pytest.raises(OSError):
        write_json({"new": True}, target)
    assert json.loads(target.read_text()) == {"old": True}


def test_python_api(good_set, calibration) -> None:
    from charuco_calib import load_calibration, undistort_image

    model = load_calibration(calibration)
    out = undistort_image(good_set / "DSC_0000.JPG", model)
    assert out.shape == (SIZE[1], SIZE[0], 3)


def test_plain_opencv_reader(good_set, calibration) -> None:
    """The documented recipe for using the JSON without this package."""
    import cv2

    cal = json.loads(calibration.read_text())
    k = np.array(cal["camera"]["camera_matrix"])
    d = np.array(cal["camera"]["distortion_coefficients"])
    img = cv2.imread(
        str(good_set / "DSC_0000.JPG"), cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR
    )
    assert [img.shape[1], img.shape[0]] == cal["camera"]["image_size"]
    new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, (img.shape[1], img.shape[0]), 0)
    assert cv2.undistort(img, k, d, None, new_k).shape == img.shape


def test_boards_command_lists_three() -> None:
    r = _run("boards")
    assert r.exit_code == 0 and all(f"{k}  " in r.output for k in "SML")
