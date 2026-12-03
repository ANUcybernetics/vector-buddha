"""Simulated installation: a room, a projected screen, visitors, and a camera.

`camera_frame` is the whole camera view, which the loop then crops to the
screen (inward gaze, through the real calibration code) or takes whole
(outward gaze). Everything here is a pure function of its arguments, so runs
are reproducible.
"""

import io

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from pydantic import BaseModel, ConfigDict, Field

from vector_buddha.imaging import from_float, to_float

type Corner = tuple[float, float]


class Scene(BaseModel):
    """Room and geometry: where the screen sits in the camera's view."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    room: str = "skimage:stereo_motorcycle"
    room_brightness: float = Field(0.6, ge=0, le=1)
    camera_size: tuple[int, int] = (1280, 720)
    screen_size: tuple[int, int] = (1920, 1080)
    # Screen TL, TR, BR, BL in camera px: keystoned, off-centre, prominent.
    screen_corners: tuple[Corner, Corner, Corner, Corner] = (
        (300, 120),
        (1010, 175),
        (965, 610),
        (255, 650),
    )


class Optics(BaseModel):
    """Projector, room light and camera."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    black_level: float = Field(0.04, ge=0, le=1, description="projector black floor")
    ambient: float = Field(
        0.05, ge=0, le=1, description="room light washing the screen"
    )
    blur_px: float = Field(1.0, ge=0, description="gaussian sigma at camera resolution")
    noise: float = Field(0.015, ge=0, description="sensor noise std on a 0-1 scale")
    saturation: float = Field(0.95, ge=0)
    jpeg_quality: int | None = Field(85, ge=1, le=100)


class Visitors(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rate: float = Field(0.0, ge=0, le=1, description="chance per step someone arrives")
    stay: float = Field(3.0, ge=1, description="mean steps a visitor stays")


class Visitor(BaseModel):
    """Someone standing between camera and screen."""

    model_config = ConfigDict(frozen=True)

    x: float  # centre, fraction of camera width
    height: float  # fraction of camera height, from the bottom edge
    colour: tuple[int, int, int]


def visitor_schedule(steps: int, visitors: Visitors, seed: int) -> list[list[Visitor]]:
    """Who is in front of the screen at each step."""
    rng = np.random.default_rng(seed)
    present: list[tuple[Visitor, int]] = []
    schedule = []
    for _ in range(steps):
        present = [(v, left - 1) for v, left in present if left > 1]
        if rng.random() < visitors.rate:
            visitor = Visitor(
                x=float(rng.uniform(0.15, 0.85)),
                height=float(rng.uniform(0.55, 0.95)),
                colour=tuple(int(c) for c in rng.integers(25, 150, size=3)),
            )
            present.append((visitor, int(rng.geometric(1 / visitors.stay))))
        schedule.append([v for v, _ in present])
    return schedule


def screen_image(drawing: Image.Image | None, scene: Scene) -> Image.Image:
    """What the projector shows: the drawing in the centred square, black around it."""
    width, height = scene.screen_size
    screen = Image.new("RGB", (width, height))
    if drawing is not None:
        side = min(width, height)
        screen.paste(
            drawing.resize((side, side), Image.Resampling.BICUBIC),
            ((width - side) // 2, (height - side) // 2),
        )
    return screen


def _silhouette(size: tuple[int, int], visitor: Visitor) -> np.ndarray:
    """Soft-edged mask of a head and shoulders rising from the bottom edge."""
    width, height = size
    mask = Image.new("L", size)
    draw = ImageDraw.Draw(mask)
    h = visitor.height * height
    cx, top = visitor.x * width, height - h
    head = 0.13 * h
    draw.ellipse((cx - head * 0.8, top, cx + head * 0.8, top + 2 * head), fill=255)
    shoulders = 0.32 * h
    draw.ellipse(
        (cx - shoulders, top + 1.9 * head, cx + shoulders, height + h * 0.6), fill=255
    )
    mask = mask.filter(ImageFilter.GaussianBlur(max(1.0, width / 400)))
    return np.asarray(mask, dtype=np.float32)[..., None] / 255.0


def camera_frame(
    screen: Image.Image,
    room: Image.Image,
    scene: Scene,
    optics: Optics,
    visitors: list[Visitor],
    noise_seed: int,
) -> Image.Image:
    """The camera's whole view of the room with `screen` projected in it."""
    size = scene.camera_size
    light = optics.black_level + (1 - optics.black_level) * to_float(screen)
    light = optics.ambient + (1 - optics.ambient) * light
    w, h = scene.screen_size
    matrix = cv2.getPerspectiveTransform(
        np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32),
        np.array(scene.screen_corners, dtype=np.float32),
    )
    warped = cv2.warpPerspective(light, matrix, size, flags=cv2.INTER_AREA)
    coverage = cv2.warpPerspective(
        np.ones((h, w), np.float32), matrix, size, flags=cv2.INTER_LINEAR
    )[..., None]
    backdrop = (
        to_float(room.resize(size, Image.Resampling.BICUBIC)) * scene.room_brightness
    )
    frame = coverage * warped + (1 - coverage) * backdrop

    for visitor in visitors:
        mask = _silhouette(size, visitor)
        frame = (
            mask * (np.array(visitor.colour, np.float32) / 255.0) + (1 - mask) * frame
        )

    if optics.blur_px > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), optics.blur_px)
    image = from_float(frame)
    if optics.saturation != 1:
        image = ImageEnhance.Color(image).enhance(optics.saturation)
    if optics.noise > 0:
        pixels = to_float(image)
        rng = np.random.default_rng(noise_seed)
        image = from_float(pixels + rng.normal(0, optics.noise, pixels.shape))
    if optics.jpeg_quality is not None:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=optics.jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            image = decoded.convert("RGB")
    return image


def normalise(image: Image.Image, low: float = 1.0, high: float = 99.0) -> Image.Image:
    """Stretch luminance so its `low`..`high` percentiles span the full range.

    One gain and offset for all channels, so hue drift survives; this undoes the
    projector's black lift and the ambient wash, which otherwise compound every
    pass until the drawing fades to pastel.
    """
    pixels = to_float(image)
    luma = pixels @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    lo, hi = np.percentile(luma, [low, high])
    if hi - lo < 1e-3:
        return image
    return from_float((pixels - lo) / (hi - lo))
