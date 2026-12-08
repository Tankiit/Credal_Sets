"""Fit expected action losses and allocate a shared intervention budget."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from random import Random
from statistics import mean

from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .records import ABSTAIN, PREDICT, Case


# Sensitivity is shared by the uncertainty ablations. Width is kept
# separate because it encodes information about ensemble disagreement.
FEATURES = {
    "confidence": (),
    "sensitivity": ("sensitivity",),
    "eu": ("sensitivity", "eu"),
    "au": ("sensitivity", "au"),
    "joint_pooled": ("sensitivity", "eu", "au"),
    "joint": ("sensitivity", "eu", "au"),
    "joint_credal": ("sensitivity", "eu", "au", "width"),
}


FULL_PROFILE = {"sensitivity", "eu", "au", "joint", "joint_credal"}


def feature_vector(case: Case, action: str, variant: str) -> list[float]:
    target = action.partition(":")[2]
    names = sorted(case.concepts)
    concepts = [case.concepts[name] for name in names]
    target_index = names.index(target) if target else None
    values = [case.confidence]
    for metric in FEATURES[variant]:
        if metric == "width":
            scores = [concept.upper - concept.lower for concept in concepts]
        else:
            scores = [getattr(concept, metric) for concept in concepts]
        values.extend((mean(scores), max(scores)))
        if variant != "joint_pooled":
            values.append(scores[target_index] if target_index is not None else mean(scores))
        if variant in FULL_PROFILE:
            values.extend(scores)
    values.extend(float(name == target) for name in names)
    return values


def split_cases(cases: list[Case], test_fraction: float, seed: int):
    groups = sorted({case.group for case in cases})
    if len(groups) < 2 or not 0 < test_fraction < 1:
        raise ValueError("Need at least two groups and a test fraction in (0, 1)")
    Random(seed).shuffle(groups)
    count = max(1, min(len(groups) - 1, round(len(groups) * test_fraction)))
    test_groups = set(groups[:count])
    train = [case for case in cases if case.group not in test_groups]
    test = [case for case in cases if case.group in test_groups]
    return train, test


@dataclass(frozen=True)
class Candidate:
    action: str
    expected_loss: float
    cost: float


class LossPolicy:
    def __init__(self, variant: str, costs: dict[str, float], abstain_loss: float | None):
        self.variant = variant
        self.costs = costs
        self.abstain_loss = abstain_loss
        self.models = {}

    def fit(self, cases: list[Case]) -> None:
        self.models.clear()
        examples = defaultdict(list)
        for case in cases:
            for action, loss in case.losses.items():
                examples[action.partition(":")[0]].append(
                    (feature_vector(case, action, self.variant), loss)
                )
        for kind, observations in examples.items():
            features, losses = zip(*observations)
            model = make_pipeline(StandardScaler(), Ridge(alpha=10))
            self.models[kind] = model.fit(features, losses)

    def candidates(self, case: Case) -> list[Candidate]:
        candidates = []
        # The keys specify actions available for this case. Outcome values
        # are used to fit and score policies, never when choosing an action.
        for action in case.losses:
            kind = action.partition(":")[0]
            if kind not in self.models:
                raise ValueError(f"Action kind {kind!r} has no training outcomes")
            vector = feature_vector(case, action, self.variant)
            estimate = float(self.models[kind].predict([vector])[0])
            cost = 0.0 if action == PREDICT else self.costs[kind]
            candidates.append(Candidate(action, min(1.0, max(0.0, estimate)), cost))
        if self.abstain_loss is not None:
            candidates.append(Candidate(ABSTAIN, self.abstain_loss, 0.0))
        return candidates


def allocate(candidate_sets: list[list[Candidate]], budget: float) -> list[str]:
    """Greedy batch allocation with at most one intervention per case."""
    choices = []
    queue = []
    for index, candidates in enumerate(candidate_sets):
        fallback = min(
            (item for item in candidates if item.cost == 0),
            key=lambda item: (item.expected_loss, item.action != PREDICT),
        )
        choices.append(fallback.action)
        for item in candidates:
            gain = fallback.expected_loss - item.expected_loss - item.cost
            if item.cost > 0 and gain > 0:
                queue.append((-gain / item.cost, index, item.action, item.cost))

    chosen = set()
    spent = 0.0
    for _, index, action, cost in sorted(queue):
        total = spent + cost
        if index in chosen or (total > budget and not math.isclose(total, budget, rel_tol=0, abs_tol=1e-12)):
            continue
        choices[index] = action
        chosen.add(index)
        spent = total
    return choices


def summarize(cases, decisions, costs, abstain_loss):
    counts = Counter(decisions)
    losses = []
    answered = []
    spend = 0.0
    for case, action in zip(cases, decisions, strict=True):
        if action == ABSTAIN:
            losses.append(abstain_loss)
        else:
            loss = case.losses[action]
            answered.append(loss)
            losses.append(loss)
            if action != PREDICT:
                spend += costs[action.partition(":")[0]]
    return {
        "mean_loss": mean(losses),
        "mean_loss_plus_cost": (sum(losses) + spend) / len(cases),
        "coverage": len(answered) / len(cases),
        "risk_on_answered": mean(answered) if answered else None,
        "intervention_spend": spend,
        "intervention_count": len(cases) - counts[PREDICT] - counts[ABSTAIN],
        "actions": dict(sorted(counts.items())),
    }


def evaluate(cases, budgets, costs, abstain_loss=None, test_fraction=0.3, seed=42,
             include_decisions=False, *, test_cases=None):
    train = cases
    if test_cases is not None:
        cases = [*train, *test_cases]
        if not train or not test_cases:
            raise ValueError("Training and test partitions must both be nonempty")
        if {case.group for case in train} & {case.group for case in test_cases}:
            raise ValueError("Training and test groups overlap")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Case IDs must be unique")
    if len({frozenset(case.concepts) for case in cases}) != 1:
        raise ValueError("Cases in an experiment must share one concept schema")
    kinds = {action.partition(":")[0] for case in cases for action in case.losses}
    missing = kinds - {PREDICT} - costs.keys()
    if missing:
        raise ValueError(f"Missing intervention costs for {', '.join(sorted(missing))}")
    if any(not math.isfinite(cost) or cost <= 0 for cost in costs.values()):
        raise ValueError("Intervention costs must be finite and positive")
    if any(not math.isfinite(budget) or budget < 0 for budget in budgets):
        raise ValueError("Budgets must be finite and nonnegative")
    if abstain_loss is not None and not 0 <= abstain_loss <= 1:
        raise ValueError("Abstention loss must lie in [0, 1]")

    if test_cases is None:
        train, test_cases = split_cases(cases, test_fraction, seed)
    test = sorted(test_cases, key=lambda case: case.id)
    variants = {}
    for variant in FEATURES:
        policy = LossPolicy(variant, costs, abstain_loss)
        policy.fit(train)
        candidates = [policy.candidates(case) for case in test]
        reports = []
        for budget in budgets:
            choices = allocate(candidates, budget)
            report = {"budget": budget, **summarize(test, choices, costs, abstain_loss)}
            if include_decisions:
                report["decisions"] = dict(zip((case.id for case in test), choices, strict=True))
            reports.append(report)
        variants[variant] = reports
    return {
        "train_cases": len(train),
        "test_cases": len(test),
        "test_groups": len({case.group for case in test}),
        "always_predict": summarize(test, [PREDICT] * len(test), costs, abstain_loss),
        "policies": variants,
    }
