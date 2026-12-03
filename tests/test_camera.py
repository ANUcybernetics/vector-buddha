"""The simulated camera: identity when neutral, degrading as params grow."""

import numpy as np
from PIL import Image

from vector_buddha.camera import CameraParams, mount, simulate
from vector_buddha.imaging import load_seed
from vector_buddha.metrics import similarity

SEED = load_seed("skimage:astronaut", 256)


def _shoot(params: CameraParams, noise_seed: int = 1) -> Image.Image:
    return simulate(SEED, SEED, params, mount(params, seed=0), noise_seed)


def test_neutral_camera_is_identity() -> None:
    assert np.array_equal(np.asarray(_shoot(CameraParams())), np.asarray(SEED))


def test_heavier_blur_and_noise_lose_more() -> None:
    scores = [
        similarity(_shoot(CameraParams(blur_px=b, noise=n)), SEED)
        for b, n in [(0.5, 0.01), (2, 0.04), (6, 0.12)]
    ]
    assert scores == sorted(scores, reverse=True)
    assert scores[-1] < 0.5


def test_mount_is_fixed_but_noise_varies() -> None:
    params = CameraParams(keystone=0.05, noise=0.05)
    assert np.array_equal(mount(params, 3), mount(params, 3))
    assert not np.array_equal(
        np.asarray(_shoot(params, 1)), np.asarray(_shoot(params, 2))
    )


def test_zoom_out_shows_the_wall() -> None:
    params = CameraParams(zoom=0.5, surround=(0, 255, 0))
    corner = _shoot(params).getpixel((2, 2))
    assert corner == (0, 255, 0)


def test_world_mix_pulls_towards_the_room() -> None:
    black = Image.new("RGB", SEED.size)
    offsets = mount(CameraParams(), 0)
    mixed = simulate(black, SEED, CameraParams(world_mix=0.5), offsets, 0)
    assert similarity(mixed, SEED) > similarity(black, SEED)


def test_preview_has_a_row_per_preset() -> None:
    from vector_buddha.sheet import camera_preview

    one = camera_preview(SEED, {"a": CameraParams()}, passes=(1, 2), thumb=64)
    three = camera_preview(
        SEED, {k: CameraParams() for k in "abc"}, passes=(1, 2), thumb=64
    )
    assert three.height > one.height
