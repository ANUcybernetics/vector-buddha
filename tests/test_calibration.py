"""Calibration against synthetic camera shots of a projected screen."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from vector_buddha.calibration import (
    Calibration,
    CalibrationError,
    detect,
    full_region,
    pattern,
    rectify,
    square_region,
)
from vector_buddha.cli import app
from vector_buddha.imaging import load_seed
from vector_buddha.metrics import similarity

SCREEN = (1920, 1080)
CAMERA = (1280, 720)
# Where the screen's TL, TR, BR, BL corners land in the camera frame: keystoned,
# off-centre, and filling well under the whole view.
KEYSTONED = [(300, 120), (1010, 175), (965, 610), (255, 650)]
ROOM = load_seed("skimage:coffee", 1280).resize(CAMERA)


def _screen_to_camera(camera_corners: list[tuple[int, int]]) -> np.ndarray:
    w, h = SCREEN
    screen = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    return cv2.getPerspectiveTransform(
        screen, np.array(camera_corners, dtype=np.float32)
    )


def shoot(shown: Image.Image, camera_corners: list[tuple[int, int]]) -> Image.Image:
    """A dim, soft, noisy camera frame of `shown` on a screen in a room."""
    matrix = _screen_to_camera(camera_corners)
    screen = cv2.warpPerspective(np.asarray(shown), matrix, CAMERA)
    mask = (
        cv2.warpPerspective(np.full(SCREEN[::-1], 255, np.uint8), matrix, CAMERA) > 127
    )
    frame = np.where(mask[..., None], screen * 0.75 + 20, np.asarray(ROOM) * 0.5)
    frame = cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 1.2)
    frame += np.random.default_rng(0).normal(0, 4, frame.shape)
    return Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8))


def _corner_error(cal: Calibration, camera_corners: list[tuple[int, int]]) -> float:
    w, h = SCREEN
    truth = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    pts = np.array(camera_corners, dtype=np.float64).reshape(-1, 1, 2)
    found = cv2.perspectiveTransform(pts, np.array(cal.homography)).reshape(-1, 2)
    return float(np.abs(found - truth).max())


def test_finds_a_keystoned_screen() -> None:
    cal = detect(shoot(pattern(*SCREEN), KEYSTONED), *SCREEN)
    assert cal.markers_found == [0, 1, 2, 3]
    assert _corner_error(cal, KEYSTONED) < 2  # screen px, at 1920 wide


def test_upside_down_camera_keeps_orientation() -> None:
    flipped = KEYSTONED[2:] + KEYSTONED[:2]  # screen TL now lands bottom-right
    cal = detect(shoot(pattern(*SCREEN), flipped), *SCREEN)
    assert _corner_error(cal, flipped) < 2


def test_survives_hidden_markers() -> None:
    frame = shoot(pattern(*SCREEN), KEYSTONED)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((230, 90, 420, 260), fill=(60, 50, 40))  # someone's head over TL
    draw.rectangle((880, 480, 1010, 640), fill=(60, 50, 40))  # and an arm over BR
    cal = detect(frame, *SCREEN)
    assert cal.markers_found == [1, 3]
    assert _corner_error(cal, KEYSTONED) < 10


def test_no_screen_is_a_clear_error() -> None:
    with pytest.raises(CalibrationError, match="found 0 of 4"):
        detect(ROOM, *SCREEN)


def test_rectify_recovers_the_drawing() -> None:
    cal = detect(shoot(pattern(*SCREEN), KEYSTONED), *SCREEN)
    drawing = load_seed("skimage:astronaut", 1080)
    shown = Image.new("RGB", SCREEN)
    shown.paste(drawing, ((SCREEN[0] - 1080) // 2, 0))

    seen = rectify(shoot(shown, KEYSTONED), cal, square_region(cal), (512, 512))
    assert similarity(seen, drawing) > 0.6
    assert similarity(seen, drawing) > similarity(ROOM, drawing) + 0.3
    full = rectify(shoot(shown, KEYSTONED), cal, full_region(cal), (960, 540))
    assert full.size == (960, 540)


def test_calibration_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    shown = tmp_path / "pattern.png"
    result = runner.invoke(
        app, ["pattern", "--screen", "1920x1080", "--out", str(shown)]
    )
    assert result.exit_code == 0, result.output

    photo = tmp_path / "photo.jpg"
    shoot(Image.open(shown).convert("RGB"), KEYSTONED).save(photo)
    cal_path = tmp_path / "calibration.json"
    result = runner.invoke(
        app, ["calibrate", str(photo), "--screen", "1920x1080", "--out", str(cal_path)]
    )
    assert result.exit_code == 0, result.output
    assert Calibration.load(cal_path).markers_found == [0, 1, 2, 3]
    assert (tmp_path / "calibration-check.png").exists()

    out = tmp_path / "rectified.png"
    result = runner.invoke(
        app, ["rectify", str(photo), str(cal_path), "--size", "300", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert Image.open(out).size == (300, 300)
