"""Image conversions shared by the loop: seeds, model input, SVG rendering."""

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import resvg_py
import skimage.data
from PIL import Image, ImageOps

# The model sees a 2048 x 2048 canvas; upstream pads non-square input with grey.
MODEL_SIZE = 2048
PAD_GREY = (127, 127, 127)

type FloatImage = np.ndarray


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto white so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def square(image: Image.Image, size: int) -> Image.Image:
    """Centre-crop to a square and resize, so the loop never needs padding."""
    upright = ImageOps.exif_transpose(image) or image
    return ImageOps.fit(
        flatten_alpha(upright), (size, size), method=Image.Resampling.BICUBIC
    )


def letterbox(image: Image.Image, size: int) -> Image.Image:
    """Pad to a black square of `size`: the model's input is always square."""
    return ImageOps.pad(
        image, (size, size), method=Image.Resampling.BICUBIC, color=(0, 0, 0)
    )


def band(image: Image.Image, aspect: float) -> Image.Image:
    """The centred band of a square image with width/height `aspect`: the inverse
    of `letterbox`, cutting a square render back to the screen's shape."""
    height = round(image.width / aspect)
    top = (image.height - height) // 2
    return image.crop((0, top, image.width, top + height))


def load_image(ref: str) -> Image.Image:
    """Load an image from a path, or `skimage:<name>` for a bundled sample."""
    if ref.startswith("skimage:"):
        data = getattr(skimage.data, ref.removeprefix("skimage:"))()
        array = data[0] if isinstance(data, tuple) else data  # stereo pairs
        return Image.fromarray(array).convert("RGB")
    with Image.open(Path(ref).expanduser()) as image:
        return flatten_alpha(ImageOps.exif_transpose(image) or image)


def load_seed(ref: str, size: int) -> Image.Image:
    """A square seed image (see `load_image` for `ref`)."""
    return square(load_image(ref), size)


def model_input(image: Image.Image) -> Image.Image:
    """Prepare an image the way upstream's inference scripts do."""
    return ImageOps.pad(
        flatten_alpha(image),
        (MODEL_SIZE, MODEL_SIZE),
        method=Image.Resampling.BICUBIC,
        color=PAD_GREY,
    )


def png_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def render_svg(svg: str, size: int) -> Image.Image:
    """Rasterise an SVG onto white at `size` x `size`. Raises ValueError if it can't."""
    png = resvg_py.svg_to_bytes(
        svg_string=svg, width=size, height=size, background="#ffffff"
    )
    with Image.open(BytesIO(bytes(png))) as image:
        return image.convert("RGB")


def to_float(image: Image.Image) -> FloatImage:
    return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def from_float(array: FloatImage) -> Image.Image:
    return Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
