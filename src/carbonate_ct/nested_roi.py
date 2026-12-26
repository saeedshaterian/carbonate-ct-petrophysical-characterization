"""Nested ROI generation, topology and boundary diagnostics."""

from __future__ import annotations

import math
import hashlib
import io

import cv2
import numpy as np

from collections import Counter
from types import MappingProxyType
from PIL import Image

def require(condition, message):
    if not condition:
        raise ValueError(message)


def scale_model_mask(model, cx, cy, scale):
    height, width = model.shape

    transform = np.array([
        [scale, 0.0, cx * (1.0 - scale)],
        [0.0, scale, cy * (1.0 - scale)],
    ], dtype=np.float64)

    scaled = cv2.warpAffine(
        model.astype(np.uint8),
        transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    return scaled > 0


def boundary_distance(envelope):
    padded = np.pad(
        envelope.astype(np.uint8),
        1,
        mode="constant",
        constant_values=0,
    )

    distance = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )

    return distance[1:-1, 1:-1]

def topology(mask):
    padded = np.pad(
        mask.astype(np.uint8),
        1,
        constant_values=0,
    )

    foreground_components = (
        cv2.connectedComponents(
            padded,
            connectivity=8,
        )[0] - 1
    )

    background_components = (
        cv2.connectedComponents(
            1 - padded,
            connectivity=4,
        )[0] - 1
    )

    holes = background_components - 1

    return foreground_components, holes


def intensity_stats(gray, mask):
    values = gray[mask].astype(np.float64)

    require(
        values.size > 1,
        "Insufficient pixels in diagnostic region",
    )

    counts = np.bincount(
        values.astype(np.uint8),
        minlength=256,
    )

    probabilities = counts[counts > 0] / values.size

    return {
        "pixel_count": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "sample_sd": float(values.std(ddof=1)),
        "p01": float(np.percentile(values, 1)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "fraction_gray_0": float(np.mean(values == 0)),
        "fraction_gray_255": float(np.mean(values == 255)),
        "entropy_bits": float(
            -np.sum(probabilities * np.log2(probabilities))
        ),
    }

def load_binary_mask(path):
    with Image.open(path) as image:
        array = np.asarray(image).copy()

    require(
        array.ndim == 2,
        f"Mask is not single-channel: {path}",
    )

    values = set(
        np.unique(array).tolist()
    )

    require(
        values.issubset({0, 1, 255}),
        f"Nonbinary mask: {path}",
    )

    require(
        not ({1, 255} <= values),
        f"Mixed foreground encoding: {path}",
    )

    mask = array > 0

    require(
        bool(mask.any()),
        f"Empty mask: {path}",
    )

    return mask


def as_binary(mask):

    arr = np.asarray(mask)

    if arr.ndim != 2 or arr.size == 0:
        raise ValueError("Expected a two-dimensional mask")

    values = set(np.unique(arr).tolist())

    if not values.issubset({0, 1, 255}):
        raise ValueError("Expected a binary mask")

    if {1, 255} <= values:
        raise ValueError("Mixed foreground encoding")

    binary = arr > 0

    if not binary.any():
        raise ValueError("Empty foreground mask")

    return binary


def nested_rois(
    envelope,
    model,
    cx,
    cy,
    scales=(0.7, 0.8, 0.9),
    boundary_guard_px=2.0,
):
    """Generate guarded masks without changing image intensities."""

    envelope = as_binary(envelope)
    model = as_binary(model)

    if envelope.shape != model.shape:
        raise ValueError("Mask shape mismatch")

    scales = tuple(scales)

    if (
        not scales
        or any(
            not math.isfinite(s) or not 0 < s <= 1
            for s in scales
        )
        or tuple(sorted(set(scales))) != scales
    ):
        raise ValueError("Expected increasing distinct ROI scales")

    h, w = envelope.shape

    if (
        not math.isfinite(cx)
        or not math.isfinite(cy)
        or not 0 <= cx < w
        or not 0 <= cy < h
    ):
        raise ValueError("Invalid model center")

    if (
        not math.isfinite(boundary_guard_px)
        or boundary_guard_px < 0
    ):
        raise ValueError("Invalid boundary guard")

    distance = boundary_distance(envelope)

    guarded = envelope & (
        distance > boundary_guard_px
    )

    result = {}
    previous = None

    for scale in scales:

        scaled = scale_model_mask(
            model, cx, cy, scale
        )

        roi = scaled & guarded

        if not roi.any():
            raise ValueError("Empty guarded ROI")

        if previous is not None and np.any(
            previous & ~roi
        ):
            raise ValueError("ROI nesting failure")

        result[scale] = roi
        previous = roi

    return result


def minimum_clearance(envelope, roi):

    envelope = as_binary(envelope)
    roi = as_binary(roi)

    if (
        envelope.shape != roi.shape
        or np.any(roi & ~envelope)
    ):
        raise ValueError("ROI lies outside its envelope")

    return float(
        boundary_distance(envelope)[roi].min()
    )


def masked_gray_statistics(gray, mask):

    gray = np.asarray(gray)
    mask = as_binary(mask)

    if gray.dtype != np.uint8 or gray.shape != mask.shape:
        raise ValueError("Expected matching uint8 grayscale data")

    return intensity_stats(gray, mask)
