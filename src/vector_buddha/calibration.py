"""Find the screen in the camera's view and crop every frame to it.

Calibration projects a pattern with an ArUco marker in each corner, finds the
markers in a camera frame, and fits a homography from camera pixels to screen
pixels using every marker corner found. Unique marker ids fix orientation, so a
rotated or upside-down camera works; any two markers are enough, so a person or
glare can hide the others.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel

_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
# Marker id for each screen corner: top-left, top-right, bottom-right, bottom-left.
CORNER_IDS = (0, 1, 2, 3)
MIN_MARKERS = 2

type Region = tuple[float, float, float, float]  # x, y, width, height in screen px


class CalibrationError(RuntimeError):
    pass


class Calibration(BaseModel):
    screen_width: int
    screen_height: int
    camera_width: int
    camera_height: int
    homography: list[list[float]]  # camera px -> screen px
    markers_found: list[int]
    error_px: float  # mean marker-corner residual, in screen px

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> Calibration:
        return cls.model_validate_json(path.read_text())


def marker_side(width: int, height: int) -> int:
    return round(min(width, height) * 0.18)


def marker_layout(width: int, height: int) -> dict[int, np.ndarray]:
    """Each marker's corners in screen px, in ArUco order (TL, TR, BR, BL)."""
    side = marker_side(width, height)
    margin = round(side * 0.25)  # white quiet zone between marker and screen edge
    origins = {
        0: (margin, margin),
        1: (width - margin - side, margin),
        2: (width - margin - side, height - margin - side),
        3: (margin, height - margin - side),
    }
    square = np.array([[0, 0], [side, 0], [side, side], [0, side]], dtype=np.float64)
    return {
        i: square + np.array(origin, dtype=np.float64) for i, origin in origins.items()
    }


def pattern(width: int, height: int) -> Image.Image:
    """The calibration image to show full screen: white, with a marker per corner."""
    canvas = np.full((height, width), 255, dtype=np.uint8)
    side = marker_side(width, height)
    for marker_id, corners in marker_layout(width, height).items():
        x, y = corners[0].astype(int)
        canvas[y : y + side, x : x + side] = cv2.aruco.generateImageMarker(
            _DICTIONARY, marker_id, side
        )
    return Image.fromarray(canvas).convert("RGB")


def detect(frame: Image.Image, screen_width: int, screen_height: int) -> Calibration:
    """Fit the camera-to-screen homography from a camera frame of the pattern."""
    grey = np.asarray(frame.convert("L"))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(_DICTIONARY, params)
    corners, ids, _ = detector.detectMarkers(grey)
    layout = marker_layout(screen_width, screen_height)
    found = {
        int(marker_id): quad.reshape(4, 2)
        for quad, marker_id in zip(
            corners, [] if ids is None else ids.ravel(), strict=True
        )
        if int(marker_id) in layout
    }
    if len(found) < MIN_MARKERS:
        raise CalibrationError(
            f"found {len(found)} of 4 corner markers (need {MIN_MARKERS}); is the "
            "pattern showing full screen and in view?"
        )
    ids_found = sorted(found)
    camera_pts = np.concatenate([found[i] for i in ids_found]).astype(np.float64)
    screen_pts = np.concatenate([layout[i] for i in ids_found])
    homography, _ = cv2.findHomography(camera_pts, screen_pts, method=0)
    if homography is None:
        raise CalibrationError("marker corners are degenerate; cannot fit a homography")
    projected = cv2.perspectiveTransform(camera_pts.reshape(-1, 1, 2), homography)
    error = float(np.linalg.norm(projected.reshape(-1, 2) - screen_pts, axis=1).mean())
    return Calibration(
        screen_width=screen_width,
        screen_height=screen_height,
        camera_width=frame.width,
        camera_height=frame.height,
        homography=homography.tolist(),
        markers_found=ids_found,
        error_px=error,
    )


def square_region(cal: Calibration) -> Region:
    """The centred square of the screen, where the drawing is shown."""
    side = min(cal.screen_width, cal.screen_height)
    return ((cal.screen_width - side) / 2, (cal.screen_height - side) / 2, side, side)


def full_region(cal: Calibration) -> Region:
    return (0, 0, cal.screen_width, cal.screen_height)


def rectify(
    frame: Image.Image,
    cal: Calibration,
    region: Region,
    size: tuple[int, int],
    zoom: float = 1.0,
    rotate_deg: float = 0.0,
) -> Image.Image:
    """Warp a camera frame so `region` of the screen fills an image of `size`.

    `zoom` > 1 and `rotate_deg` turn the crop about its centre: a deliberate
    framing offset, which makes the feedback loop spiral.
    """
    x, y, w, h = region
    out_w, out_h = size
    to_output = np.array(
        [[out_w / w, 0, -x * out_w / w], [0, out_h / h, -y * out_h / h], [0, 0, 1]]
    )
    theta = np.deg2rad(rotate_deg)
    cos, sin = zoom * np.cos(theta), zoom * np.sin(theta)
    cx, cy = out_w / 2, out_h / 2
    twist = np.array(
        [
            [cos, -sin, cx - cos * cx + sin * cy],
            [sin, cos, cy - sin * cx - cos * cy],
            [0, 0, 1],
        ]
    )
    matrix = twist @ to_output @ np.array(cal.homography)
    warped = cv2.warpPerspective(
        np.asarray(frame.convert("RGB")), matrix, (out_w, out_h), flags=cv2.INTER_LINEAR
    )
    return Image.fromarray(warped)


def check_image(frame: Image.Image, cal: Calibration, height: int = 540) -> Image.Image:
    """The camera frame with the found screen outlined, beside the rectified screen."""
    w, h = cal.screen_width, cal.screen_height
    screen = np.array([[[0, 0]], [[w, 0]], [[w, h]], [[0, h]]], dtype=np.float64)
    outline = cv2.perspectiveTransform(screen, np.linalg.inv(np.array(cal.homography)))
    shot = np.asarray(frame.convert("RGB")).copy()
    thickness = max(2, frame.width // 300)
    cv2.polylines(shot, [outline.astype(np.int32)], True, (255, 0, 160), thickness)
    left = Image.fromarray(shot)
    left = left.resize((round(left.width * height / left.height), height))
    right = rectify(frame, cal, full_region(cal), (round(w * height / h), height))
    both = Image.new("RGB", (left.width + right.width + 8, height), (255, 255, 255))
    both.paste(left, (0, 0))
    both.paste(right, (left.width + 8, 0))
    return both
