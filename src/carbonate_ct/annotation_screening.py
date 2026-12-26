"""Conservative annotation-candidate and spatial-window screening."""

from __future__ import annotations

import math
import hashlib
import io

import cv2
import numpy as np

from collections import Counter
from types import MappingProxyType
from PIL import Image

from .nested_roi import as_binary

BOUNDARY_SEARCH_PX = 12
MIN_COMPONENT_AREA = 3


def detect_candidates(gray, envelope, threshold):
    """
    Detect bright connected components with external
    support or proximity to the specimen boundary.

    This is a conservative screening heuristic.
    It does not establish semantic annotation identity.
    """

    h, w = gray.shape

    # Padding avoids artificial distance behavior
    # when the specimen touches the image border.

    padded = np.pad(
        envelope.astype(np.uint8),
        1,
        constant_values=0,
    )

    inside_distance = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )[1:-1, 1:-1]

    outside = ~envelope

    boundary_band = (
        envelope
        & (inside_distance <= BOUNDARY_SEARCH_PX)
    )

    bright = gray >= threshold

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            bright.astype(np.uint8),
            connectivity=8,
        )
    )

    candidate_mask = np.zeros(
        (h, w), dtype=bool
    )

    records = []

    for label in range(1, n):

        area = int(
            stats[label, cv2.CC_STAT_AREA]
        )

        if area < MIN_COMPONENT_AREA:
            continue

        component = labels == label

        external_pixels = int(
            np.count_nonzero(component & outside)
        )

        boundary_pixels = int(
            np.count_nonzero(component & boundary_band)
        )

        if external_pixels == 0 and boundary_pixels == 0:
            continue

        candidate_mask |= component

        records.append({
            "component_id": label,
            "threshold": threshold,
            "area_px": area,
            "outside_envelope_px": external_pixels,
            "boundary_band_px": boundary_pixels,
            "x": int(stats[label, cv2.CC_STAT_LEFT]),
            "y": int(stats[label, cv2.CC_STAT_TOP]),
            "width": int(stats[label, cv2.CC_STAT_WIDTH]),
            "height": int(stats[label, cv2.CC_STAT_HEIGHT]),
        })

    return candidate_mask, records

def window_mask(shape, width_fraction, height_fraction):

    h, w = shape

    x1 = min(w, math.ceil(w * width_fraction))
    y0 = max(0, h - math.ceil(h * height_fraction))

    mask = np.zeros(shape, dtype=bool)

    mask[y0:h, 0:x1] = True

    return mask, (0, y0, x1, h)


def separation_distance(region, roi):

    if np.any(region & roi):
        return 0.0

    distance = cv2.distanceTransform(
        (~region).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )

    return float(distance[roi].min())


def screen_candidates(
    gray,
    envelope,
    thresholds=(200, 220, 240, 250),
):
    """Return potential bright boundary-supported components.

    This heuristic is not semantic annotation detection.
    Zero overlap does not establish annotation absence.
    """

    gray = np.asarray(gray)
    envelope = as_binary(envelope)

    if (
        gray.dtype != np.uint8
        or gray.shape != envelope.shape
    ):
        raise ValueError("Expected matching uint8 grayscale data")

    thresholds = tuple(thresholds)

    if not thresholds or any(
        not isinstance(t, (int, np.integer))
        or not 1 <= t <= 255
        for t in thresholds
    ):
        raise ValueError("Invalid brightness thresholds")

    result = np.zeros(gray.shape, dtype=bool)
    records = []

    for threshold in thresholds:

        mask, components = detect_candidates(
            gray,
            envelope,
            threshold,
        )

        result |= mask
        records.extend(components)

    return result, records
