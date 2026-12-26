"""Exploratory two-dimensional specimen geometry screening."""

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

CONFIG = MappingProxyType({
    "thresholds": (25, 40, 60),
    "reference_threshold": 40,
    "minimum_area_fraction": 0.40,
    "minimum_threshold_iou": 0.95,
    "minimum_transverse_axis_ratio": 0.85,
    "minimum_transverse_model_iou": 0.88,
    "minimum_longitudinal_model_iou": 0.85,
    "maximum_center_offset_fraction": 0.10,
    "minimum_contour_points": 12,
    "morphology_kernel": 3,
})


def mask_iou(first, second):

    a = first > 0
    b = second > 0

    union = np.count_nonzero(a | b)

    if union == 0:
        return 0.0

    return float(
        np.count_nonzero(a & b) / union
    )


def detect_outer_boundary(gray, threshold):

    height, width = gray.shape

    foreground = (
        gray >= threshold
    ).astype(np.uint8) * 255

    kernel_size = CONFIG["morphology_kernel"]

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )

    cleaned = cv2.morphologyEx(
        foreground,
        cv2.MORPH_CLOSE,
        kernel,
    )

    contours, _ = cv2.findContours(
        cleaned,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    if not contours:
        return None

    contour = max(
        contours,
        key=cv2.contourArea,
    )

    if len(contour) < CONFIG[
        "minimum_contour_points"
    ]:
        return None

    # Fill only the external contour.
    # Internal dark regions remain part
    # of the specimen envelope.

    mask = np.zeros_like(gray)

    cv2.drawContours(
        mask,
        [contour],
        -1,
        255,
        thickness=cv2.FILLED,
    )

    area = int(
        np.count_nonzero(mask)
    )

    area_fraction = (
        area / (height * width)
    )

    perimeter = float(
        cv2.arcLength(contour, True)
    )

    contour_area = float(
        cv2.contourArea(contour)
    )

    circularity = (
        4 * math.pi * contour_area
        / (perimeter ** 2)
        if perimeter > 0
        else 0.0
    )

    border_pixels = int(
        np.count_nonzero(mask[0, :])
        + np.count_nonzero(mask[-1, :])
        + np.count_nonzero(mask[1:-1, 0])
        + np.count_nonzero(mask[1:-1, -1])
    )

    return {
        "mask": mask,
        "contour": contour,
        "area_px": area,
        "area_fraction": float(area_fraction),
        "perimeter_px": perimeter,
        "circularity": float(circularity),
        "border_pixels": border_pixels,
    }


def fit_geometry(boundary, panel_type):

    contour = boundary["contour"]
    envelope = boundary["mask"]

    height, width = envelope.shape

    model = np.zeros_like(envelope)

    if panel_type == "TRANSVERSE":

        ellipse = cv2.fitEllipse(contour)

        (cx, cy), (a, b), angle = ellipse

        cv2.ellipse(
            model,
            ellipse,
            255,
            thickness=cv2.FILLED,
        )

        model_type = "FITTED_ELLIPSE"

    else:

        rectangle = cv2.minAreaRect(contour)

        (cx, cy), (a, b), angle = rectangle

        vertices = np.rint(
            cv2.boxPoints(rectangle)
        ).astype(np.int32)

        cv2.fillConvexPoly(
            model,
            vertices,
            255,
        )

        model_type = "ROTATED_RECTANGLE"

    major = float(max(a, b))
    minor = float(min(a, b))

    require(
        minor > 0 and major > 0,
        "Degenerate geometry model",
    )

    major_angle = (
        float(angle)
        + (90.0 if b > a else 0.0)
    ) % 180.0

    center_offset = math.hypot(
        cx - (width - 1) / 2,
        cy - (height - 1) / 2,
    ) / min(width, height)

    return {
        "model_type": model_type,
        "model_mask": model,
        "center_x_px": float(cx),
        "center_y_px": float(cy),
        "major_axis_px": major,
        "minor_axis_px": minor,
        "axis_ratio": minor / major,
        "major_axis_angle_deg": major_angle,
        "center_offset_fraction": float(
            center_offset
        ),
        "model_iou": mask_iou(
            envelope,
            model,
        ),
    }


def geometry_review(
    boundary,
    geometry,
    panel_type,
    stability,
):

    flags = []

    if boundary["area_fraction"] < CONFIG[
        "minimum_area_fraction"
    ]:
        flags.append("LOW_ENVELOPE_AREA")

    if stability < CONFIG[
        "minimum_threshold_iou"
    ]:
        flags.append("THRESHOLD_SENSITIVITY")

    if geometry["center_offset_fraction"] > CONFIG[
        "maximum_center_offset_fraction"
    ]:
        flags.append("CENTER_OFFSET")

    if panel_type == "TRANSVERSE":

        if geometry["axis_ratio"] < CONFIG[
            "minimum_transverse_axis_ratio"
        ]:
            flags.append("LOW_AXIS_RATIO")

        if geometry["model_iou"] < CONFIG[
            "minimum_transverse_model_iou"
        ]:
            flags.append("ELLIPSE_MISMATCH")

    else:

        if geometry["model_iou"] < CONFIG[
            "minimum_longitudinal_model_iou"
        ]:
            flags.append("RECTANGLE_MISMATCH")

    return flags


def analyze_specimen(gray, panel_type):
    """Estimate a two-dimensional specimen envelope and geometry."""

    gray = np.asarray(gray)

    if (
        gray.ndim != 2
        or gray.dtype != np.uint8
        or min(gray.shape) < 3
    ):
        raise ValueError("Expected a uint8 grayscale panel")

    if panel_type not in {"TRANSVERSE", "LONGITUDINAL"}:
        raise ValueError("Unsupported CT panel type")

    boundaries = {
        t: detect_outer_boundary(gray, t)
        for t in CONFIG["thresholds"]
    }

    reference = boundaries[CONFIG["reference_threshold"]]

    if reference is None:
        raise ValueError("Reference specimen boundary not detected")

    stability = min(
        mask_iou(reference["mask"], item["mask"])
        if item is not None else 0.0
        for item in boundaries.values()
    )

    geometry = fit_geometry(reference, panel_type)

    flags = geometry_review(
        reference,
        geometry,
        panel_type,
        stability,
    )

    return {
        "boundary": reference,
        "geometry": geometry,
        "minimum_threshold_iou": stability,
        "review_flags": flags,
        "geometry_screen_pass": not flags,
    }
