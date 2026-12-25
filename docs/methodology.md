# Numerical methodology

## Image statistics

First-order features are calculated from masked
uint8 grayscale observations. Histogram entropy
uses base-2 logarithms.

## Texture

Gray levels are quantized before constructing
symmetric, normalized co-occurrence matrices.
Only pairs with both endpoints inside the supplied
mask contribute to the matrix.

## Spatial variability

Semivariance is one-half of the mean squared
difference between paired observations.

Trend-residual decomposition retains the cross
term rather than assuming independent components.

Regional variance is partitioned into weighted
within-region and between-region components.

## Axial variability

Lagged increments are used to quantify local
variation along numerical profiles.

## Petrophysical and temporal analysis

The package preserves selected Decimal median
and rank-association routines. Undefined temporal
associations retain explicit status messages.

## Parent-core integration

Pairwise agreement distinguishes concordant,
discordant and tied comparisons.

## Verification boundary

Function bodies are preserved through AST-checked
extraction. Synthetic tests verify selected
numerical contracts. Full experimental reproduction
requires additional historical workflows and data.
