
"""Synthetic demonstration of report-image CT preprocessing."""

import cv2
import numpy as np

from carbonate_ct import report_layout
from carbonate_ct import panel_io
from carbonate_ct import specimen_geometry
from carbonate_ct import nested_roi
from carbonate_ct import annotation_screening


def main():

    print("REPORT-IMAGE PREPROCESSING")
    print("Synthetic data only; not experimental measurements")

    report = np.zeros((730, 520), dtype=np.uint8)

    for y in (5, 132, 259):
        for x in (5, 135, 265, 395):
            report[y:y+120, x:x+120] = 150

    for y in (388, 490):
        for x in (5, 265):
            report[y:y+95, x:x+240] = 150

    report[600:710, 140:380] = 150

    layout = report_layout.detect_report_layout(report)

    assert layout["layout_pass"]
    assert len(layout["panels"]) == 17

    print("Detected report panels:", len(layout["panels"]))

    rgb = np.repeat(report[:, :, None], 3, axis=2)

    panel = panel_io.crop_panel(
        rgb, layout["panels"][0]["box"]
    )

    png = panel_io.encode_lossless_png(panel)

    print("Lossless first-panel PNG bytes:", len(png))

    specimen = np.zeros((160, 160), dtype=np.uint8)

    cv2.circle(specimen, (80, 80), 70, 120, -1)

    specimen[65:95, 65:95] = 90

    result = specimen_geometry.analyze_specimen(
        specimen, "TRANSVERSE"
    )

    assert result["geometry_screen_pass"]

    envelope = result["boundary"]["mask"] > 0
    model = result["geometry"]["model_mask"] > 0

    masks = nested_roi.nested_rois(
        envelope,
        model,
        result["geometry"]["center_x_px"],
        result["geometry"]["center_y_px"],
    )

    candidates, components = (
        annotation_screening.screen_candidates(
            specimen, envelope
        )
    )

    for scale, mask in masks.items():

        statistics = nested_roi.masked_gray_statistics(
            specimen, mask
        )

        print(
            f"ROI{round(scale * 100)} | "
            f"pixels={int(mask.sum())} | "
            f"mean={statistics['mean']:.4f} | "
            f"entropy={statistics['entropy_bits']:.4f} | "
            f"clearance_px="
            f"{nested_roi.minimum_clearance(envelope, mask):.4f}"
        )

        assert nested_roi.topology(mask) == (1, 0)
        assert not np.any(mask & ~envelope)

    print("Annotation-candidate components:", len(components))

    print(
        "Candidate overlap pixels:",
        int(np.count_nonzero(candidates & masks[0.8])),
    )

    print("Physical calibration: not established")
    print("Annotation absence: not established")
    print("SYNTHETIC DEMONSTRATION: PASS")


if __name__ == "__main__":
    main()
