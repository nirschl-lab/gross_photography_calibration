# Provenance (plan D1): copied from nirschl-lab/autoradiography_image@01a6a49e2ffc
# tests/charuco_calib/test_optics.py; upstream sha256 8e3e1924f13a29a5.
"""Tests for src/charuco_calib/optics.py: does a photo match the calibrated optics?"""

from __future__ import annotations

import pytest

from charuco_calib.optics import compare_optics

D850 = ["NIKON D850", "3136524", "60mm f/2.8", 60.0, 3.0]


def test_exact_match_is_clean():
    assert compare_optics(tuple(D850), [D850]) == ([], [])


def test_different_body_serial_is_a_mismatch():
    actual = ("NIKON D850", "9999999", "60mm f/2.8", 60.0, 3.0)
    mismatches, notes = compare_optics(actual, [D850])
    assert len(mismatches) == 1 and "body serial" in mismatches[0]
    assert "'9999999'" in mismatches[0] and "'3136524'" in mismatches[0]
    assert notes == []


def test_different_camera_lens_and_focal_length_are_all_reported():
    actual = ("Canon PowerShot A3100 IS", "3136524", "105mm", 105.0, 3.0)
    mismatches, _ = compare_optics(actual, [D850])
    text = " ".join(mismatches)
    assert "camera model" in text and "lens" in text and "focal length" in text


def test_focal_length_within_exif_rounding_matches():
    actual = ("NIKON D850", "3136524", "60mm f/2.8", 60.004, 3.0)
    assert compare_optics(actual, [D850]) == ([], [])


def test_f_number_difference_only_warns():
    actual = ("NIKON D850", "3136524", "60mm f/2.8", 60.0, 3.5)
    mismatches, notes = compare_optics(actual, [D850])
    assert mismatches == []
    assert len(notes) == 1 and "f-number" in notes[0]


def test_fields_missing_from_the_exif_are_noted_not_rejected():
    actual = ("NIKON D850", None, None, 60.0, None)
    mismatches, notes = compare_optics(actual, [D850])
    assert mismatches == []
    assert any("body serial" in n for n in notes) and any("lens" in n for n in notes)


@pytest.mark.parametrize("configurations", [None, []])
def test_a_calibration_with_no_optics_cannot_check_anything(configurations):
    mismatches, notes = compare_optics(tuple(D850), configurations)
    assert mismatches == []
    assert notes and "records no optics configuration" in notes[0]


def test_matching_any_recorded_configuration_is_enough():
    other = ["NIKON D850", "3136524", "105mm", 105.0, 4.0]
    assert compare_optics(tuple(D850), [other, D850]) == ([], [])


def test_with_no_match_the_closest_configuration_is_reported():
    other = ["Canon", "1", "x", 1.0, 1.0]
    actual = ("NIKON D850", "3136524", "60mm f/2.8", 85.0, 3.0)
    mismatches, _ = compare_optics(actual, [other, D850])
    assert len(mismatches) == 1 and "focal length" in mismatches[0]
