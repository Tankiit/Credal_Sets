"""Replay buying a single label with disjoint ChaosNLI vote panels."""

from random import Random

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from .records import Case
from .research_models import (
    concept_profile, ensemble_probabilities, fit_ensemble, normalized_entropy,
)


def partitions(examples, seed):
    groups = sorted({example.group for example in examples})
    if len(groups) < 4:
        raise ValueError("ChaosNLI needs at least four distinct premise groups")
    Random(seed).shuffle(groups)
    middle = len(groups) // 2
    end = 3 * len(groups) // 4
    return tuple(
        [example for example in examples if example.group in group]
        for group in (set(groups[:middle]), set(groups[middle:end]), set(groups[end:]))
    )


def vote_panels(counts, rng):
    review = rng.multivariate_hypergeometric(counts, sum(counts) // 2)
    return review, np.asarray(counts) - review


def vote_risk(probabilities, counts):
    frequencies = counts / sum(counts)
    # Expected multiclass Brier loss over a held-out vote, scaled to [0, 1].
    return float((1 + probabilities @ probabilities - 2 * frequencies @ probabilities) / 2)


def reviewed_risk(prior, review_panel, evaluation_panel, strength):
    updates = (strength * prior + np.eye(3)) / (strength + 1)
    risks = [vote_risk(updated, evaluation_panel) for updated in updates]
    return float((review_panel / sum(review_panel)) @ risks)


def text(example):
    return example.premise + " [SEP] " + example.hypothesis


def run_chaosnli(examples, seed, members, strength):
    base, train, test = partitions(examples, seed)
    vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1, 2), max_features=12000)
    features = vectorizer.fit_transform([text(example) for example in base])
    vote_arrays = np.array([example.votes for example in base])
    models = fit_ensemble(features, vote_arrays.argmax(axis=1), seed, members)
    entropy_model = Ridge(alpha=1).fit(
        features, normalized_entropy(vote_arrays / vote_arrays.sum(axis=1, keepdims=True))
    )
    rng = np.random.default_rng(seed)
    train_cases, _ = build_cases(train, vectorizer, models, entropy_model, rng, strength)
    test_cases, diagnostics = build_cases(test, vectorizer, models, entropy_model, rng, strength)
    return train_cases, test_cases, {"base_train_cases": len(base), **diagnostics}


def build_cases(examples, vectorizer, models, entropy_model, rng, strength):
    features = vectorizer.transform([text(example) for example in examples])
    predictions = ensemble_probabilities(models, features)
    ambiguity = np.clip(entropy_model.predict(features), 0, 1)
    cases, reference = [], []
    for item, heads, score in zip(examples, predictions, ambiguity, strict=True):
        review, evaluation = vote_panels(item.votes, rng)
        prior = heads.mean(axis=0)
        chosen = int(prior.argmax())
        profile = concept_profile(heads[:, chosen], score, 1)
        losses = {
            "predict": vote_risk(prior, evaluation),
            "review:relation": reviewed_risk(prior, review, evaluation, strength),
        }
        cases.append(Case(item.id, item.group, float(prior.max()), {"relation": profile}, losses))
        reference.append(float(normalized_entropy(evaluation / sum(evaluation))))
    correlate = len(reference) > 1 and np.ptp(reference) > 0 and np.ptp(ambiguity) > 0
    return cases, {
        "au_mae_to_heldout_vote_entropy": float(np.mean(np.abs(ambiguity - reference))),
        "au_spearman_to_heldout_vote_entropy": float(spearmanr(ambiguity, reference).statistic)
        if correlate else None,
    }
