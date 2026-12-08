"""Replay a single evidence acquisition per WiCE claim."""

import numpy as np

from .records import Case, Concept
from .research_models import (
    claim_probabilities, concept_profile, ensemble_probabilities, evidence_features,
    fit_ensemble, lexical_ranking, normalized_entropy,
)


def contexts(claim, subclaim, initial, extra, mode):
    scores, ranking = lexical_ranking(subclaim.text, claim.evidence)
    base = tuple(ranking[:initial])
    if mode == "oracle" and subclaim.evidence_sets:
        additional = min(subclaim.evidence_sets, key=lambda group: (len(set(group) - set(base)), group))
    elif mode == "lexical":
        additional = tuple(ranking[initial:initial + extra])
    else:
        additional = ()
    updated = tuple(dict.fromkeys((*base, *additional)))
    return [
        evidence_features(subclaim.text, claim.evidence, scores, chosen)
        for chosen in (base, updated)
    ]


def fit_wice(claims, initial, extra, seed, members):
    features, labels = [], []
    for claim in claims:
        for part in claim.subclaims:
            # Expose the verifier to both low- and higher-evidence inputs during fitting.
            features.extend(contexts(claim, part, initial, extra, "lexical"))
            labels.extend((part.label, part.label))
    return fit_ensemble(np.array(features), labels, seed, members)


def wice_cases(claims, model, initial, extra, mode, slots):
    for claim in claims:
        inputs = [row for part in claim.subclaims
                  for row in contexts(claim, part, initial, extra, mode)]
        heads = ensemble_probabilities(model, np.array(inputs))
        baseline = heads[::2]
        reviewed = heads[1::2]
        subclaim_probs = baseline.mean(axis=1)
        task = claim_probabilities(subclaim_probs)
        losses = {"predict": float(task.argmax() != claim.label)}
        concepts = {}
        for index, (prior, after) in enumerate(zip(baseline, reviewed, strict=True)):
            name = f"subclaim_{index + 1}"
            modified = subclaim_probs.copy()
            modified[index] = (1, 0, 0)
            low = claim_probabilities(modified)
            modified[index] = (0, 0, 1)
            high = claim_probabilities(modified)
            sensitivity = np.abs(low - high).sum() / 2
            # This entropy is a predictive ambiguity proxy for WiCE.
            concepts[name] = concept_profile(
                prior[:, 2], normalized_entropy(prior).mean(), sensitivity
            )
            modified[index] = after.mean(axis=0)
            losses[f"retrieve:{name}"] = float(
                claim_probabilities(modified).argmax() != claim.label
            )
        for index in range(len(concepts), slots):
            concepts[f"subclaim_{index + 1}"] = Concept(0, 0, 0, 0, 0)
        yield Case(claim.id, claim.id, float(task.max()), concepts, losses)
