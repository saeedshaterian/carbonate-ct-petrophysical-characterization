"""Generate reproducible synthetic scientific figures."""

from pathlib import Path

import argparse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from carbonate_ct.geometry import controlled_roi
from carbonate_ct.trend import fit_spatial_trend

from carbonate_ct.pressure import (
    matched_pressure_response,
)

from carbonate_ct.robustness import (
    selection_sensitivity,
)


def save(fig, destination, name):

    fig.savefig(
        destination / f"{name}.png",
        dpi=200,
        bbox_inches="tight",
    )

    fig.savefig(
        destination / f"{name}.svg",
        bbox_inches="tight",
        metadata={"Date": None},
    )

    plt.close(fig)


def ct_figure(destination):

    rng = np.random.default_rng(42)

    y, x = np.indices((128, 128))

    image = (
        100 + 0.3*x + 0.2*y
        + rng.normal(0, 4, x.shape)
    )

    mask, values = controlled_roi(
        image, (63.5, 63.5), 60, 0.8
    )

    result = fit_spatial_trend(
        image, mask, degree=1
    )

    fig, axes = plt.subplots(
        1, 3,
        figsize=(12, 4.4),
        constrained_layout=True,
    )

    a = axes[0].imshow(
        image, cmap="gray"
    )

    axes[0].contour(
        mask.astype(float),
        levels=[0.5],
        colors=["#D97706"],
        linewidths=1.5,
    )

    axes[0].set_title("A. Synthetic image and ROI")

    b = axes[1].imshow(
        result["trend"],
        cmap="viridis",
    )

    axes[1].set_title("B. Fitted spatial trend")

    residual = result["residual"]

    bound = np.nanmax(np.abs(residual))

    c = axes[2].imshow(
        residual,
        cmap="RdBu_r",
        vmin=-bound,
        vmax=bound,
    )

    axes[2].set_title("C. Residual heterogeneity")

    for ax, artist in zip(axes, [a, b, c]):

        ax.set_xlabel("Pixel column")
        ax.set_ylabel("Pixel row")

        fig.colorbar(
            artist,
            ax=ax,
            shrink=0.72,
            label="Synthetic intensity",
        )

    fig.suptitle(
        "Spatial decomposition | Synthetic demonstration",
        fontsize=14,
    )

    save(
        fig, destination,
        "fig01_synthetic_ct_decomposition",
    )


def pressure_figure(destination):

    reference = [
        (1000, 1.0),
        (2000, 0.8),
        (3000, 0.6),
    ]

    observed = [
        (1000, 0.9),
        (2000, 0.6),
        (3000, 0.3),
    ]

    records = matched_pressure_response(
        reference, observed
    )

    p = [
        float(r["pressure"])
        for r in records
    ]

    a = [
        float(r["reference_median"])
        for r in records
    ]

    b = [
        float(r["observed_median"])
        for r in records
    ]

    changes = [
        float(r["relative_change_percent"])
        for r in records
    ]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.4),
        constrained_layout=True,
    )

    axes[0].plot(
        p, a, "o-",
        label="Reference",
        color="#245B83",
    )

    axes[0].plot(
        p, b, "s--",
        label="Observed",
        color="#B45309",
    )

    axes[0].set_xlabel(
        "Synthetic pressure coordinate"
    )

    axes[0].set_ylabel(
        "Synthetic property value"
    )

    axes[0].set_title(
        "A. Exact-coordinate matching"
    )

    axes[0].legend(frameon=False)

    axes[1].bar(
        [str(int(v)) for v in p],
        changes,
        color="#245B83",
    )

    axes[1].axhline(
        0, color="black", linewidth=0.8
    )

    axes[1].set_xlabel(
        "Synthetic pressure coordinate"
    )

    axes[1].set_ylabel(
        "Signed relative change (%)"
    )

    axes[1].set_title(
        "B. Pressure-matched response"
    )

    for ax in axes:

        ax.grid(alpha=0.2)

    fig.suptitle(
        "Petrophysical response | Synthetic demonstration",
        fontsize=14,
    )

    save(
        fig, destination,
        "fig02_synthetic_pressure_response",
    )


def robustness_figure(destination):

    records = selection_sensitivity(
        {
            "P1": [1.0],
            "P2": [1.5, 2.0, 2.5],
            "P3": [2.2, 3.0, 3.5, 4.0],
        },
        {"P1": 10, "P2": 20, "P3": 30},
    )

    scores = np.array([
        r["score"] for r in records
    ]).reshape(3, 4)

    fig, ax = plt.subplots(
        figsize=(7, 5),
        constrained_layout=True,
    )

    artist = ax.imshow(
        scores,
        cmap="RdBu",
        vmin=-3,
        vmax=3,
    )

    for i in range(3):

        for j in range(4):

            ax.text(
                j, i,
                str(scores[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if abs(scores[i, j]) >= 2
                    else "black"
                ),
                fontsize=13,
            )

    ax.set_xticks(
        range(4),
        ["2.2", "3.0", "3.5", "4.0"],
    )

    ax.set_yticks(
        range(3),
        ["1.5", "2.0", "2.5"],
    )

    ax.set_xlabel(
        "Parent P3 descriptor selection"
    )

    ax.set_ylabel(
        "Parent P2 descriptor selection"
    )

    ax.set_title(
        "Deterministic selection sensitivity\n"
        "Synthetic demonstration; P1 fixed at 1.0"
    )

    fig.colorbar(
        artist,
        ax=ax,
        label="Concordant minus discordant pairs",
    )

    save(
        fig, destination,
        "fig03_synthetic_selection_sensitivity",
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    matplotlib.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.hashsalt": "carbonate-ct-v010",
    })

    ct_figure(args.output)
    pressure_figure(args.output)
    robustness_figure(args.output)

    print("SYNTHETIC FIGURES GENERATED: 3")
    print("PNG AND SVG FILES GENERATED: 6")
    print("EXPERIMENTAL DATA USED: FALSE")


if __name__ == "__main__":
    main()
