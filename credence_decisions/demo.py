"""Synthetic sentiment and QA interventions for smoke tests."""

from random import Random

from .records import Case, Concept


DEMO_COSTS = {
    "sentiment": {"verify": 0.06, "clarify": 0.12},
    "qa": {"retrieve": 0.06, "clarify": 0.12},
}


def demo_cases(task: str, groups: int, seed: int):
    rng = Random(seed)
    names = ("food", "service", "ambiance", "noise") if task == "sentiment" else (
        "entity", "time"
    )
    for group in range(groups):
        difficult_concept = rng.choice(names)
        for variant in range(2):
            concepts = {}
            for name in names:
                width = rng.uniform(0.06, 0.65)
                lower = rng.uniform(0, 1 - width)
                concepts[name] = Concept(
                    eu=width**2 / 4,
                    au=rng.random(),
                    lower=lower,
                    upper=lower + width,
                    sensitivity=rng.uniform(0.6, 1.0) if name == difficult_concept
                    else rng.uniform(0.05, 0.55),
                )
            main = concepts[difficult_concept]
            confidence = 0.95 - 0.20 * main.au - 1.5 * main.eu
            base_risk = min(0.98, 0.10 + 3.2 * main.eu + 0.60 * main.au)
            outcome_draw = rng.random()
            losses = {"predict": float(outcome_draw < base_risk)}
            for name, concept in concepts.items():
                action = "verify" if task == "sentiment" else "retrieve"
                gains = {
                    action: concept.sensitivity * (2.9 * concept.eu) * (1 - 0.5 * concept.au),
                    "clarify": concept.sensitivity * 0.52 * concept.au,
                }
                for kind, gain in gains.items():
                    losses[f"{kind}:{name}"] = float(outcome_draw < max(0, base_risk - gain))
            yield Case(f"{task}-{group}-{variant}", f"{task}-{group}", confidence, concepts, losses)
