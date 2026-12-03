"""Image similarity for tracking whether a loop settles, drifts or dissolves."""

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

_SIZE = 256


def _grey(image: Image.Image) -> np.ndarray:
    small = image.convert("L").resize((_SIZE, _SIZE), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float64) / 255.0


def similarity(a: Image.Image, b: Image.Image) -> float:
    """SSIM of two images on a 256 x 256 greyscale grid (1.0 means identical)."""
    return float(structural_similarity(_grey(a), _grey(b), data_range=1.0))
