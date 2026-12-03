"""The simulated installation: screen placement, visitors, normalisation."""

import numpy as np
from PIL import Image

from vector_buddha.calibration import detect, pattern, rectify, square_region
from vector_buddha.imaging import load_image, load_seed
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
DRAWING = load_seed("skimage:astronaut", 512)


def _calibrate():
    shot = camera_frame(pattern(*SCENE.screen_size), ROOM, SCENE, OPTICS, [], 0)
    return detect(shot, *SCENE.screen_size)


def test_drawing_lands_where_calibration_finds_it() -> None:
    cal = _calibrate()
    assert cal.error_px < 3
    frame = camera_frame(screen_image(DRAWING, SCENE), ROOM, SCENE, OPTICS, [], 1)
    seen = normalise(rectify(frame, cal, square_region(cal), (512, 512)))
    assert similarity(seen, DRAWING) > 0.5
    dark = camera_frame(screen_image(None, SCENE), ROOM, SCENE, OPTICS, [], 1)
    unseen = rectify(dark, cal, square_region(cal), (512, 512))
    assert similarity(seen, DRAWING) > similarity(unseen, DRAWING) + 0.3


def test_visitor_blocks_part_of_the_drawing() -> None:
    cal = _calibrate()
    shown = screen_image(DRAWING, SCENE)
    alone = camera_frame(shown, ROOM, SCENE, OPTICS, [], 1)
    visitor = Visitor(x=0.45, height=0.7, colour=(40, 30, 30))
    visited = camera_frame(shown, ROOM, SCENE, OPTICS, [visitor], 1)
    region = square_region(cal)
    a = rectify(alone, cal, region, (256, 256))
    b = rectify(visited, cal, region, (256, 256))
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
    plain = rectify(frame, cal, square_region(cal), (256, 256))
    zoomed = rectify(frame, cal, square_region(cal), (256, 256), zoom=1.5)
    centre = plain.crop((43, 43, 213, 213)).resize((256, 256))
    assert similarity(zoomed, centre) > similarity(zoomed, plain) + 0.1
