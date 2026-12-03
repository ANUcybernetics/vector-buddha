"""Simulated projector-and-camera path between one generation and the next.

The projector washes out blacks, the room leaks into the frame, the camera sees
the wall through its own framing and lens, and the sensor adds noise and
compression. Framing and keystone are fixed for a run (the camera is mounted
once); noise is fresh every frame.
"""

import io

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from pydantic import BaseModel, ConfigDict, Field

from vector_buddha.imaging import from_float, to_float


class CameraParams(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    black_level: float = Field(0.0, ge=0, le=1, description="projector black floor")
    world_mix: float = Field(
        0.0, ge=0, le=1, description="share of the frame that is the room (the seed)"
    )
    zoom: float = Field(
        1.0, gt=0, description="> 1 means the projection fills more of the frame"
    )
    rotate_deg: float = 0.0
    shift: tuple[float, float] = Field((0.0, 0.0), description="fraction of frame size")
    keystone: float = Field(
        0.0,
        ge=0,
        le=0.25,
        description="max corner displacement, fraction of frame size",
    )
    blur_px: float = Field(0.0, ge=0, description="gaussian radius at working size")
    noise: float = Field(0.0, ge=0, description="sensor noise std on a 0-1 scale")
    saturation: float = Field(1.0, ge=0)
    jpeg_quality: int | None = Field(None, ge=1, le=100)
    surround: tuple[int, int, int] = Field(
        (24, 24, 24), description="wall colour outside the projection"
    )


def mount(params: CameraParams, seed: int) -> np.ndarray:
    """Keystone corner offsets for one camera mounting, shape (4, 2)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-params.keystone, params.keystone, size=(4, 2))


def _frame_corners(size: int) -> np.ndarray:
    return np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)


def sensor_corners(params: CameraParams, offsets: np.ndarray, size: int) -> np.ndarray:
    """Where the projection's corners land on the camera sensor."""
    theta = np.deg2rad(params.rotate_deg)
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    )
    centred = _frame_corners(size) - size / 2
    placed = (centred @ rotation.T) * params.zoom + size / 2
    return placed + (np.array(params.shift) + offsets) * size


def perspective_coeffs(output: np.ndarray, source: np.ndarray) -> tuple[float, ...]:
    """PIL PERSPECTIVE coefficients mapping `output` corner points to `source` points."""
    rows = []
    rhs = []
    for (x, y), (u, v) in zip(output, source, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.extend([u, v])
    solution = np.linalg.solve(np.array(rows), np.array(rhs))
    return tuple(float(c) for c in solution)


def simulate(
    projected: Image.Image,
    world: Image.Image,
    params: CameraParams,
    offsets: np.ndarray,
    noise_seed: int,
) -> Image.Image:
    """What the camera sees when `projected` is on the wall in front of `world`."""
    size = projected.width
    light = params.black_level + (1 - params.black_level) * to_float(projected)
    room = to_float(world.resize(projected.size, Image.Resampling.BICUBIC))
    frame = from_float((1 - params.world_mix) * light + params.world_mix * room)

    corners = sensor_corners(params, offsets, size)
    if not np.allclose(corners, _frame_corners(size)):
        frame = frame.transform(
            frame.size,
            Image.Transform.PERSPECTIVE,
            perspective_coeffs(corners, _frame_corners(size)),
            Image.Resampling.BICUBIC,
            fillcolor=params.surround,
        )
    if params.blur_px > 0:
        frame = frame.filter(ImageFilter.GaussianBlur(params.blur_px))
    if params.saturation != 1:
        frame = ImageEnhance.Color(frame).enhance(params.saturation)
    if params.noise > 0:
        rng = np.random.default_rng(noise_seed)
        pixels = to_float(frame)
        frame = from_float(pixels + rng.normal(0, params.noise, pixels.shape))
    if params.jpeg_quality is not None:
        buffer = io.BytesIO()
        frame.save(buffer, format="JPEG", quality=params.jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            frame = decoded.convert("RGB")
    return frame
