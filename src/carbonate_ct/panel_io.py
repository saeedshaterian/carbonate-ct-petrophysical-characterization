"""Pixel-preserving panel extraction and PNG encoding."""

from __future__ import annotations

import math
import hashlib
import io

import cv2
import numpy as np

from collections import Counter
from types import MappingProxyType
from PIL import Image

def pixel_sha256(array):

    array = np.ascontiguousarray(array)

    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def intersection_area(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    width = max(
        0,
        min(ax + aw, bx + bw)
        - max(ax, bx),
    )

    height = max(
        0,
        min(ay + ah, by + bh)
        - max(ay, by),
    )

    return width * height


def crop_panel(rgb, box):
    """Extract an RGB panel without interpolation or enhancement."""

    rgb = np.asarray(rgb)

    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected a uint8 RGB image")

    if len(box) != 4 or any(
        not isinstance(v, (int, np.integer))
        for v in box
    ):
        raise ValueError("Expected integer x, y, width, height")

    x, y, w, h = box
    height, width = rgb.shape[:2]

    if (
        x < 0 or y < 0 or w <= 0 or h <= 0
        or x + w > width or y + h > height
    ):
        raise ValueError("Panel box lies outside the image")

    return np.array(
        rgb[y:y+h, x:x+w, :],
        copy=True,
        order="C",
    )


def encode_lossless_png(rgb):
    """Return PNG bytes after decoded-pixel equality verification."""

    rgb = np.asarray(rgb)

    if (
        rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
        or rgb.size == 0
    ):
        raise ValueError("Expected a nonempty uint8 RGB image")

    buffer = io.BytesIO()

    Image.fromarray(rgb).save(
        buffer,
        format="PNG",
        compress_level=6,
    )

    result = buffer.getvalue()

    with Image.open(io.BytesIO(result)) as image:
        decoded = np.asarray(image.convert("RGB"))

    if not np.array_equal(decoded, rgb):
        raise RuntimeError("Lossless PNG verification failed")

    return result
