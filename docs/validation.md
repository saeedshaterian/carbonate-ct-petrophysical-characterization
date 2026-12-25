# Validation scope

The software includes synthetic numerical
contract tests for selected historical and
independently implemented algorithms.

## Historical functions

Twenty-four functions were extracted with
preservation of their Python abstract syntax
trees.

AST preservation establishes structural
equivalence of the extracted function bodies.
It does not establish equivalence of complete
historical workflows or their runtime contexts.

## Independent implementations

The controlled ROI, polynomial trend,
pressure-matching and selection-sensitivity
modules were implemented separately.

Their validation uses synthetic inputs with
analytically interpretable expected results.

## Experimental boundary

No original laboratory observations are
required to run the public examples.

Full experimental reproduction, independent
scientific replication and predictive
validation are outside this release scope.
