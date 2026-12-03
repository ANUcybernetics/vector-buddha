"""The simulated installation: screen placement, visitors, normalisation."""

import numpy as np
from PIL import Image, ImageOps

from vector_buddha.calibration import detect, full_region, pattern, rectify
from vector_buddha.imaging import band, letterbox, load_image
from vector_buddha.metrics import similarity
from vector_buddha.scene import (
    Optics,
    Scene,
    Visitor,
    Visitors,
    camera_frame,
    normalise,
    screen_image,
    visitor_schedule,
)

SCENE = Scene()
OPTICS = Optics()
ROOM = load_image(SCENE.room)
DRAWING = ImageOps.fit(load_image("skimage:astronaut"), (512, 288))
WIDE = (512, 288)


def _calibrate():
    shot = camera_frame(pattern(*SCENE.screen_size), ROOM, SCENE, OPTICS, [], 0)
    return detect(shot, *SCENE.screen_size)


def test_drawing_lands_where_calibration_finds_it() -> None:
    cal = _calibrate()
    assert cal.error_px < 3
    frame = camera_frame(screen_image(DRAWING, SCENE), ROOM, SCENE, OPTICS, [], 1)
    seen = normalise(rectify(frame, cal, full_region(cal), WIDE))
    assert similarity(seen, DRAWING) > 0.5
    dark = camera_frame(screen_image(None, SCENE), ROOM, SCENE, OPTICS, [], 1)
    unseen = rectify(dark, cal, full_region(cal), WIDE)
    assert similarity(seen, DRAWING) > similarity(unseen, DRAWING) + 0.3


def test_visitor_blocks_part_of_the_drawing() -> None:
    cal = _calibrate()
    shown = screen_image(DRAWING, SCENE)
    alone = camera_frame(shown, ROOM, SCENE, OPTICS, [], 1)
    visitor = Visitor(x=0.45, height=0.7, colour=(40, 30, 30))
    visited = camera_frame(shown, ROOM, SCENE, OPTICS, [visitor], 1)
    region = full_region(cal)
    a = rectify(alone, cal, region, WIDE)
    b = rectify(visited, cal, region, WIDE)
    assert similarity(b, DRAWING) < similarity(a, DRAWING)


def test_visitor_schedule() -> None:
    assert visitor_schedule(50, Visitors(rate=0), 1) == [[]] * 50
    busy = visitor_schedule(50, Visitors(rate=1, stay=2), 1)
    assert all(busy)
    assert busy == visitor_schedule(50, Visitors(rate=1, stay=2), 1)
    some = visitor_schedule(400, Visitors(rate=0.2, stay=3), 7)
    present = sum(1 for step in some if step) / len(some)
    assert 0.2 < present < 0.8


def test_normalise_undoes_a_washed_out_frame() -> None:
    washed = Image.fromarray((np.asarray(DRAWING) * 0.5 + 100).astype(np.uint8))
    restored = np.asarray(normalise(washed)).astype(int)
    assert restored.min() <= 5 and restored.max() >= 250
    assert similarity(normalise(washed), DRAWING) > similarity(washed, DRAWING)


def test_spiral_crop_zooms_in() -> None:
    cal = _calibrate()
    frame = camera_frame(screen_image(DRAWING, SCENE), ROOM, SCENE, OPTICS, [], 1)
    plain = rectify(frame, cal, full_region(cal), WIDE)
    zoomed = rectify(frame, cal, full_region(cal), WIDE, zoom=1.5)
    centre = plain.crop((85, 48, 427, 240)).resize(WIDE)
    assert similarity(zoomed, centre) > similarity(zoomed, plain) + 0.1


def test_band_undoes_letterbox() -> None:
    boxed = letterbox(DRAWING, 512)
    assert boxed.size == (512, 512)
    assert boxed.getpixel((256, 10)) == (0, 0, 0)
    assert band(boxed, 512 / 288).size == (512, 288)
    assert similarity(band(boxed, 512 / 288), DRAWING) > 0.95


def test_drawing_fills_the_screen() -> None:
    screen = screen_image(DRAWING, SCENE)
    assert screen.size == SCENE.screen_size
    assert screen.getpixel((5, 5)) != (0, 0, 0)
