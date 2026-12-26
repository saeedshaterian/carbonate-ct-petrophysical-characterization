
import cv2
import numpy as np
import pytest

from carbonate_ct import report_layout as layout
from carbonate_ct import panel_io
from carbonate_ct import specimen_geometry as geometry
from carbonate_ct import nested_roi as roi
from carbonate_ct import annotation_screening as annotation


def synthetic_specimen():

    image = np.zeros((160, 160), dtype=np.uint8)

    cv2.circle(image, (80, 80), 70, 120, -1)

    return image


def test_foreground_runs():
    assert layout.runs([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]


def test_box_iou():
    assert layout.box_iou(
        (0, 0, 10, 10),
        (5, 0, 10, 10),
    ) == pytest.approx(1/3)


def test_fixed_report_layout():

    image = np.zeros((730, 520), dtype=np.uint8)

    for y in (5, 132, 259):
        for x in (5, 135, 265, 395):
            image[y:y+120, x:x+120] = 150

    for y in (388, 490):
        for x in (5, 265):
            image[y:y+95, x:x+240] = 150

    image[600:710, 140:380] = 150

    result = layout.detect_report_layout(image)

    assert result["layout_pass"]
    assert len(result["panels"]) == 17
    assert result["threshold"] == 40


def test_invalid_report_layout():

    image = np.zeros((200, 200), dtype=np.uint8)

    assert not layout.detect_report_layout(image)["layout_pass"]


def test_crop_and_png():

    image = np.arange(
        20 * 30 * 3,
        dtype=np.uint8,
    ).reshape(20, 30, 3)

    crop = panel_io.crop_panel(
        image, (3, 5, 10, 8)
    )

    assert np.array_equal(crop, image[5:13, 3:13])
    assert not np.shares_memory(crop, image)

    png = panel_io.encode_lossless_png(crop)

    assert png.startswith(b"\x89PNG")


def test_outside_crop_rejected():

    image = np.zeros((20, 20, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        panel_io.crop_panel(image, (19, 19, 5, 5))


def test_transverse_geometry():

    result = geometry.analyze_specimen(
        synthetic_specimen(),
        "TRANSVERSE",
    )

    assert result["geometry_screen_pass"]
    assert result["minimum_threshold_iou"] == 1
    assert result["geometry"]["model_iou"] > 0.97


def test_longitudinal_geometry():

    image = np.zeros((120, 240), dtype=np.uint8)

    image[12:108, 12:228] = 120

    result = geometry.analyze_specimen(
        image, "LONGITUDINAL"
    )

    assert result["geometry_screen_pass"]
    assert result["geometry"]["model_iou"] > 0.98


def test_internal_dark_pixels_preserved():

    image = synthetic_specimen()

    image[75:85, 75:85] = 0

    result = geometry.analyze_specimen(
        image, "TRANSVERSE"
    )

    assert result["boundary"]["mask"][80, 80] == 255


def test_nested_rois():

    result = geometry.analyze_specimen(
        synthetic_specimen(),
        "TRANSVERSE",
    )

    envelope = result["boundary"]["mask"]
    model = result["geometry"]["model_mask"]

    masks = roi.nested_rois(
        envelope,
        model,
        result["geometry"]["center_x_px"],
        result["geometry"]["center_y_px"],
    )

    assert set(masks) == {0.7, 0.8, 0.9}

    assert not np.any(
        masks[0.7] & ~masks[0.8]
    )

    assert not np.any(
        masks[0.8] & ~masks[0.9]
    )

    for mask in masks.values():
        assert roi.topology(mask) == (1, 0)
        assert roi.minimum_clearance(
            envelope, mask
        ) > 2


def test_topology_hole():

    mask = np.ones((20, 20), dtype=bool)
    mask[8:12, 8:12] = False

    assert roi.topology(mask) == (1, 1)


def test_statistics():

    image = np.array(
        [[0, 255], [0, 255]],
        dtype=np.uint8,
    )

    result = roi.masked_gray_statistics(
        image,
        np.ones((2, 2), dtype=bool),
    )

    assert result["mean"] == pytest.approx(127.5)
    assert result["entropy_bits"] == pytest.approx(1.0)


def test_annotation_candidates():

    image = np.zeros((100, 100), dtype=np.uint8)
    envelope = np.zeros_like(image, dtype=bool)

    envelope[10:90, 10:90] = True
    image[10:90, 10:90] = 120

    image[10:15, 20:25] = 255
    image[45:50, 45:50] = 255

    mask, records = annotation.screen_candidates(
        image, envelope
    )

    assert mask[12, 22]
    assert not mask[47, 47]
    assert records


def test_window_separation():

    window, bounds = annotation.window_mask(
        (100, 100), 0.2, 0.2
    )

    assert bounds == (0, 80, 20, 100)
    assert window.sum() == 400

    mask = np.zeros((100, 100), dtype=bool)

    mask[40:60, 40:60] = True

    assert annotation.separation_distance(
        window, mask
    ) > 0

    assert annotation.separation_distance(
        window, window
    ) == 0


def test_invalid_masks():

    with pytest.raises(ValueError):
        roi.as_binary(
            np.array([[0, 1, 255]])
        )
