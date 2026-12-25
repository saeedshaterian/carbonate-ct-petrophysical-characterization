"""Deterministic parent-level sensitivity analysis."""

from itertools import combinations, product
from math import isfinite


def pairwise_agreement(descriptors, responses):

    if set(descriptors) != set(responses):
        raise ValueError("Parent identities differ")

    parents = sorted(descriptors)

    if len(parents) < 2:
        raise ValueError("At least two parents required")

    for values in (descriptors, responses):

        if not all(
            isfinite(float(v))
            for v in values.values()
        ):
            raise ValueError("Nonfinite comparison")

    concordant = discordant = tied = 0

    for a, b in combinations(parents, 2):

        x = (
            (descriptors[a] > descriptors[b])
            - (descriptors[a] < descriptors[b])
        )

        y = (
            (responses[a] > responses[b])
            - (responses[a] < responses[b])
        )

        if x == 0 or y == 0:
            tied += 1

        elif x == y:
            concordant += 1

        else:
            discordant += 1

    return {
        "concordant": concordant,
        "discordant": discordant,
        "tied": tied,
        "score": concordant - discordant,
        "pair_count":
            concordant + discordant + tied,
    }


def selection_sensitivity(
    samples_by_parent,
    responses,
    max_scenarios=100000,
):
    """Enumerate one observed descriptor per parent.

    Enumeration frequencies are not probabilities
    or confidence levels.
    """

    if set(samples_by_parent) != set(responses):
        raise ValueError("Parent identities differ")

    parents = sorted(samples_by_parent)

    candidates = [
        tuple(samples_by_parent[p])
        for p in parents
    ]

    count = 1

    for values in candidates:

        if not values:
            raise ValueError("Empty parent sample set")

        count *= len(values)

    if count > max_scenarios:
        raise ValueError("Scenario limit exceeded")

    results = []

    for indices in product(*[
        range(len(values))
        for values in candidates
    ]):

        descriptors = {
            parent: candidates[i][indices[i]]
            for i, parent in enumerate(parents)
        }

        agreement = pairwise_agreement(
            descriptors, responses
        )

        results.append({
            "selection_indices": dict(
                zip(parents, indices)
            ),
            "descriptor_values": descriptors,
            **agreement,
        })

    return results


def summarize_sensitivity(records):

    if not records:
        raise ValueError("No scenarios")

    full_c = full_d = full_t = mixed = 0

    for row in records:

        n = row["pair_count"]

        if row["concordant"] == n:
            full_c += 1

        elif row["discordant"] == n:
            full_d += 1

        elif row["tied"] == n:
            full_t += 1

        else:
            mixed += 1

    return {
        "scenario_count": len(records),
        "fully_concordant": full_c,
        "fully_discordant": full_d,
        "fully_tied": full_t,
        "mixed": mixed,
        "minimum_score": min(
            r["score"] for r in records
        ),
        "maximum_score": max(
            r["score"] for r in records
        ),
        "all_selections_fully_concordant":
            full_c == len(records),
    }
