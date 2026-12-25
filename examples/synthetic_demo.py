import numpy as np

from carbonate_ct.first_order import calculate_features
from carbonate_ct.texture import quantize, glcm, texture_features
from carbonate_ct.spatial import paired_values, pair_metrics
from carbonate_ct.temporal import rank_correlation

def main():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, size=(64, 64),
        dtype=np.uint8,
    )

    mask = np.ones(
        image.shape, dtype=bool
    )

    features, counts = calculate_features(
        image[mask]
    )

    from carbonate_ct.texture import LEVELS

    levels = min(LEVELS)

    q = quantize(image, levels)

    matrix, pairs = glcm(
        q, mask, levels, 0, 1
    )

    a, b = paired_values(
        image, mask, 0, 1
    )

    spatial = pair_metrics(
        a, b,
        float(image.mean()),
        float(image.var()),
    )

    rho, status = rank_correlation(
        [1, 2, 3, 4],
        [4, 3, 2, 1],
    )

    print("SYNTHETIC DEMONSTRATION")
    print("Not experimental measurements")
    print("Pixels:", counts.sum())
    print("Entropy:", features["shannon_entropy_bits"])
    print("GLCM pairs:", pairs)
    print("Texture:", texture_features(matrix))
    print("Semivariance:", spatial["semivariance"])
    print("Rank association:", rho, status)

if __name__ == "__main__":
    main()
