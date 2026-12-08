"""Small CPU baselines for producing logged intervention outcomes."""

import re
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression

from .records import Concept


def fit_ensemble(features, labels, seed, members):
    labels = np.asarray(labels)
    if set(labels) != {0, 1, 2}:
        raise ValueError("The classifier training split must include all three labels")
    if members < 2:
        raise ValueError("The ensemble needs at least two members")
    rng = np.random.default_rng(seed)
    buckets = [np.flatnonzero(labels == label) for label in range(3)]
    models = []
    for _ in range(members):
        sample = np.concatenate([rng.choice(bucket, len(bucket)) for bucket in buckets])
        model = LogisticRegression(max_iter=400)
        models.append(model.fit(features[sample], labels[sample]))
    return models


def ensemble_probabilities(models, features):
    return np.stack([model.predict_proba(features) for model in models], axis=1)


def normalized_entropy(probabilities):
    safe = np.maximum(probabilities, np.finfo(float).tiny)
    return -(probabilities * np.log(safe)).sum(axis=-1) / np.log(probabilities.shape[-1])


def concept_profile(support, ambiguity, sensitivity):
    return Concept(
        eu=float(np.var(support)), au=float(ambiguity),
        lower=float(np.min(support)), upper=float(np.max(support)),
        sensitivity=float(sensitivity),
    )


def words(text):
    return set(re.findall(r"\b\w+\b", text.casefold()))


def lexical_ranking(text, sentences):
    query = words(text)
    documents = [words(sentence) for sentence in sentences]
    counts = Counter(token for document in documents for token in document)
    weights = {token: np.log(1 + len(sentences) / (1 + counts[token])) for token in query}
    total = sum(weights.values()) or 1.0
    scores = [sum(weights[token] for token in sorted(query & document)) / total
              for document in documents]
    ranking = sorted(range(len(sentences)), key=lambda index: (-scores[index], index))
    return np.array(scores), ranking


def evidence_features(claim, sentences, scores, chosen):
    query = words(claim)
    context = words(" ".join(sentences[index] for index in chosen))
    numerals = {token for token in query if token.isdigit()}
    negation = {"no", "never", "not", "none"}
    evidence_scores = scores[list(chosen)]
    return [
        float(evidence_scores.max()) if chosen else 0.0,
        float(evidence_scores.mean()) if chosen else 0.0,
        len(query & context) / max(1, len(query)),
        len(numerals & context) / max(1, len(numerals)),
        float(bool(numerals)),
        float(bool(query & negation) != bool(context & negation)),
        np.log1p(len(context)),
        np.log1p(len(chosen)),
    ]


def claim_probabilities(subclaims):
    unsupported = np.prod(subclaims[:, 0])
    supported = np.prod(subclaims[:, 2])
    return np.array([unsupported, max(0.0, 1 - unsupported - supported), supported])
