import numpy as np

from carbonate_ct.geometry import controlled_roi
from carbonate_ct.trend import fit_spatial_trend

from carbonate_ct.pressure import (
    matched_pressure_response,
    summarize_response,
)

from carbonate_ct.robustness import (
    selection_sensitivity,
    summarize_sensitivity,
)


def main():

    rng = np.random.default_rng(42)

    y, x = np.indices((128, 128))

    image = (
        100 + 0.3*x + 0.2*y
        + rng.normal(0, 4, x.shape)
    )

    mask, values = controlled_roi(
        image, (63.5, 63.5), 60, 0.8
    )

    trend = fit_spatial_trend(
        image, mask, degree=1
    )

    pressure = matched_pressure_response(
        [(1000, 1.0), (2000, 0.8), (3000, 0.6)],
        [(1000, 0.9), (2000, 0.6), (3000, 0.3)],
    )

    sensitivity = selection_sensitivity(
        {
            "P1": [1.0],
            "P2": [1.5, 2.0, 2.5],
            "P3": [2.2, 3.0, 3.5, 4.0],
        },
        {"P1": 10, "P2": 20, "P3": 30},
    )

    print("INTEGRATED SYNTHETIC DEMONSTRATION")
    print("Not experimental measurements")
    print("ROI pixels:", len(values))

    print(
        "Spatial variance reduction:",
        trend["variance_reduction_percent"],
    )

    print(
        "Pressure response:",
        summarize_response(pressure),
    )

    print(
        "Selection sensitivity:",
        summarize_sensitivity(sensitivity),
    )


if __name__ == "__main__":
    main()
