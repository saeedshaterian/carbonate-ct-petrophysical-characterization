"""Fixed-profile report layout detection and threshold sensitivity."""

from __future__ import annotations

import math
import hashlib
import io

import cv2
import numpy as np

from collections import Counter
from types import MappingProxyType
from PIL import Image

CONFIG = MappingProxyType({
    "foreground_thresholds": (25, 40, 60),
    "row_projection_fraction": 0.20,
    "column_projection_fraction": 0.20,
    "minimum_row_height_fraction": 0.085,
    "minimum_column_width_fraction": 0.12,
    "minimum_component_fill": 0.50,
    "transverse_aspect_range": (0.80, 1.25),
    "longitudinal_aspect_range": (1.60, 3.20),
    "optical_aspect_range": (1.30, 3.50),
    "minimum_threshold_iou": 0.85,
    "maximum_ct_panel_overlap_iou": 0.01,
})

EXPECTED = MappingProxyType({
    "TRANSVERSE": 12,
    "LONGITUDINAL": 4,
    "NORMAL_LIGHT": 1,
})


def runs(active, minimum_length=1):

    active = np.asarray(
        active,
        dtype=bool,
    )

    padded = np.concatenate(
        (
            [False],
            active,
            [False],
        )
    )

    changes = np.diff(
        padded.astype(np.int8)
    )

    starts = np.flatnonzero(
        changes == 1
    )

    ends = np.flatnonzero(
        changes == -1
    )

    return [
        (int(a), int(b))
        for a, b in zip(starts, ends)
        if b - a >= minimum_length
    ]


def foreground_mask(gray, threshold):

    return (
        gray >= threshold
    ).astype(np.uint8) * 255


def box_iou(a, b):

    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    iw = max(
        0,
        min(ax + aw, bx + bw)
        - max(ax, bx),
    )

    ih = max(
        0,
        min(ay + ah, by + bh)
        - max(ay, by),
    )

    intersection = iw * ih

    union = (
        aw * ah
        + bw * bh
        - intersection
    )

    return (
        intersection / union
        if union else 0.0
    )


def largest_component(mask, x0, y0, x1, y1):

    region = mask[y0:y1, x0:x1]

    if region.size == 0:
        return None

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            region,
            connectivity=8,
        )
    )

    if count <= 1:
        return None

    index = 1 + int(
        np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )
    )

    x, y, w, h, area = (
        int(v) for v in stats[index]
    )

    if w <= 0 or h <= 0:
        return None

    return {
        "box": (
            x0 + x,
            y0 + y,
            w,
            h,
        ),
        "component_area_px": area,
        "fill_fraction": area / (w * h),
    }


def detect_row_bands(mask):

    height, width = mask.shape

    projection = np.mean(
        mask > 0,
        axis=1,
    )

    active = (
        projection
        >= CONFIG["row_projection_fraction"]
    )

    minimum_height = max(
        1,
        int(
            height
            * CONFIG[
                "minimum_row_height_fraction"
            ]
        ),
    )

    bands = runs(
        active,
        minimum_height,
    )

    return bands, projection


def detect_columns(mask, y0, y1):

    height, width = mask.shape

    projection = np.mean(
        mask[y0:y1, :] > 0,
        axis=0,
    )

    active = (
        projection
        >= CONFIG["column_projection_fraction"]
    )

    minimum_width = max(
        1,
        int(
            width
            * CONFIG[
                "minimum_column_width_fraction"
            ]
        ),
    )

    columns = runs(
        active,
        minimum_width,
    )

    return columns


def classify_panel(box, category):

    x, y, width, height = box

    aspect = width / height

    key = {
        "TRANSVERSE":
            "transverse_aspect_range",

        "LONGITUDINAL":
            "longitudinal_aspect_range",

        "NORMAL_LIGHT":
            "optical_aspect_range",
    }[category]

    low, high = CONFIG[key]

    return low <= aspect <= high


def detect_layout(gray, threshold):

    height, width = gray.shape

    mask = foreground_mask(
        gray,
        threshold,
    )

    bands, projection = detect_row_bands(
        mask
    )

    result = {
        "threshold": threshold,
        "row_bands": bands,
        "panels": [],
        "issues": [],
    }

    if len(bands) != 6:

        result["issues"].append(
            f"ROW_BAND_COUNT_{len(bands)}"
        )

        return result, mask, projection

    for row_index, (y0, y1) in enumerate(
        bands
    ):

        if row_index < 3:

            category = "TRANSVERSE"
            expected_columns = 4

        elif row_index < 5:

            category = "LONGITUDINAL"
            expected_columns = 2

        else:

            category = "NORMAL_LIGHT"
            expected_columns = 1

        columns = detect_columns(
            mask,
            y0,
            y1,
        )

        if len(columns) != expected_columns:

            result["issues"].append(
                f"ROW_{row_index + 1}_"
                f"COLUMN_COUNT_{len(columns)}"
            )

            continue

        for col_index, (x0, x1) in enumerate(
            columns
        ):

            # Expand search boundaries slightly
            # to recover curved specimen edges.

            pad_x = max(
                2,
                int(width * 0.012),
            )

            pad_y = max(
                2,
                int(height * 0.015),
            )

            left = max(
                0,
                x0 - pad_x,
            )

            right = min(
                width,
                x1 + pad_x,
            )

            top = max(
                0,
                y0 - pad_y,
            )

            bottom = min(
                height,
                y1 + pad_y,
            )

            if col_index > 0:

                previous_end = columns[
                    col_index - 1
                ][1]

                left = max(
                    left,
                    (previous_end + x0) // 2,
                )

            if col_index + 1 < len(columns):

                next_start = columns[
                    col_index + 1
                ][0]

                right = min(
                    right,
                    (x1 + next_start) // 2,
                )

            if row_index > 0:

                previous_end = bands[
                    row_index - 1
                ][1]

                top = max(
                    top,
                    (previous_end + y0) // 2,
                )

            if row_index + 1 < len(bands):

                next_start = bands[
                    row_index + 1
                ][0]

                bottom = min(
                    bottom,
                    (y1 + next_start) // 2,
                )

            component = largest_component(
                mask,
                left,
                top,
                right,
                bottom,
            )

            if component is None:

                result["issues"].append(
                    f"EMPTY_COMPONENT_"
                    f"{row_index + 1}_"
                    f"{col_index + 1}"
                )

                continue

            if category == "TRANSVERSE":

                number = (
                    row_index * 4
                    + col_index + 1
                )

                panel_id = f"T{number:02d}"

            elif category == "LONGITUDINAL":

                number = (
                    (row_index - 3) * 2
                    + col_index + 1
                )

                panel_id = f"L{number:02d}"

            else:

                number = 1
                panel_id = "N01"

            box = component["box"]

            geometry_ok = classify_panel(
                box,
                category,
            )

            fill_ok = (
                component["fill_fraction"]
                >= CONFIG[
                    "minimum_component_fill"
                ]
            )

            if not geometry_ok:

                result["issues"].append(
                    f"{panel_id}_ASPECT_FAILURE"
                )

            if not fill_ok:

                result["issues"].append(
                    f"{panel_id}_FILL_FAILURE"
                )

            result["panels"].append({
                "panel_id": panel_id,
                "panel_type": category,
                "panel_number": number,
                "row_index": row_index + 1,
                "column_index": col_index + 1,
                "box": box,
                "component_area_px":
                    component["component_area_px"],
                "fill_fraction":
                    component["fill_fraction"],
                "geometry_pass": geometry_ok,
                "fill_pass": fill_ok,
            })

    counts = Counter(
        panel["panel_type"]
        for panel in result["panels"]
    )

    for category, expected in EXPECTED.items():

        if counts[category] != expected:

            result["issues"].append(
                f"{category}_COUNT_"
                f"{counts[category]}"
            )

    return result, mask, projection


def layout_score(result):

    counts = Counter(
        panel["panel_type"]
        for panel in result["panels"]
    )

    count_error = sum(
        abs(
            counts[category] - expected
        )
        for category, expected
        in EXPECTED.items()
    )

    return (
        count_error,
        len(result["issues"]),
        abs(result["threshold"] - 40),
    )


def evaluate_stability(selected, alternatives):

    for panel in selected["panels"]:

        scores = []

        for alternative in alternatives:

            if (
                alternative["threshold"]
                == selected["threshold"]
            ):
                continue

            matches = [
                item
                for item in alternative["panels"]
                if item["panel_id"]
                == panel["panel_id"]
            ]

            if len(matches) == 1:

                scores.append(
                    box_iou(
                        panel["box"],
                        matches[0]["box"],
                    )
                )

        panel["threshold_comparisons"] = len(
            scores
        )

        panel["minimum_threshold_iou"] = (
            min(scores)
            if scores else None
        )

        panel["threshold_stability_pass"] = (
            len(scores) == 2
            and min(scores)
            >= CONFIG["minimum_threshold_iou"]
        )


def detect_report_layout(gray, thresholds=(25, 40, 60)):
    """Screen a fixed 12-transverse, 4-longitudinal, 1-optical layout."""

    gray = np.asarray(gray)

    if (
        gray.ndim != 2
        or gray.dtype != np.uint8
        or gray.size == 0
    ):
        raise ValueError("Expected a nonempty uint8 grayscale image")

    thresholds = tuple(thresholds)

    if (
        len(thresholds) != 3
        or len(set(thresholds)) != 3
        or any(
            not isinstance(t, (int, np.integer))
            or not 1 <= t <= 255
            for t in thresholds
        )
    ):
        raise ValueError("Expected three distinct integer thresholds")

    alternatives = [
        detect_layout(gray, t)[0]
        for t in thresholds
    ]

    selected = min(alternatives, key=layout_score)

    evaluate_stability(selected, alternatives)

    panels = selected["panels"]

    ct = [
        p for p in panels
        if p["panel_type"] != "NORMAL_LIGHT"
    ]

    overlap = max(
        (
            box_iou(a["box"], b["box"])
            for i, a in enumerate(ct)
            for b in ct[i + 1:]
        ),
        default=0.0,
    )

    selected["maximum_ct_panel_overlap_iou"] = overlap

    selected["layout_pass"] = (
        len(panels) == 17
        and not selected["issues"]
        and all(
            p["threshold_stability_pass"]
            for p in panels
        )
        and overlap <= CONFIG["maximum_ct_panel_overlap_iou"]
    )

    return selected
