# Scientific algorithm expansion

This package includes two categories of routines:

1. AST-preserved functions extracted from historical
   research workflows.
2. Independently implemented numerical utilities
   inspired by the scientific methods of the project.

The second category includes controlled circular ROI
extraction, polynomial spatial trend fitting, exact
pressure-coordinate comparison and deterministic
parent-level selection sensitivity.

## Interpretation boundaries

Circular ROI extraction requires user-supplied geometry.
Automatic historical boundary detection is not reproduced.

Pressure comparisons require compatible properties,
representations and pressure units. No interpolation
or unit conversion is performed.

Relative responses with zero reference values remain
undefined. Missing properties are not imputed.

Parent-level sensitivity enumerates observed selections.
Scenario frequencies are not probability estimates.

Spatial intensity statistics do not establish physical
CT calibration or absolute mineral density.

The independently implemented routines have synthetic
numerical tests but have not been established as fully
equivalent to the historical experimental workflows.
