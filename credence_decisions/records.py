"""Decision records shared by sentiment, QA, and other tasks."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path


PREDICT = "predict"
ABSTAIN = "abstain"


@dataclass(frozen=True)
class Concept:
    eu: float
    au: float
    lower: float
    upper: float
    sensitivity: float

    def __post_init__(self):
        if not (0 <= self.lower <= self.upper <= 1):
            raise ValueError("Credal bounds must satisfy 0 <= lower <= upper <= 1")
        for value in (self.eu, self.au, self.sensitivity):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Concept scores must be finite and nonnegative")


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    confidence: float
    concepts: dict[str, Concept]
    losses: dict[str, float]

    def __post_init__(self):
        if not self.id or not self.group or not self.concepts:
            raise ValueError("Each case needs an ID, a group, and at least one concept")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        if PREDICT not in self.losses or ABSTAIN in self.losses:
            raise ValueError("Losses must include predict. Abstention is priced separately.")
        for action, loss in self.losses.items():
            kind, separator, target = action.partition(":")
            if not kind or (separator and (kind == PREDICT or target not in self.concepts)):
                raise ValueError(f"Invalid action name {action!r}")
            if kind == ABSTAIN or not 0 <= loss <= 1:
                raise ValueError(f"Invalid loss for {action!r}")


def read_cases(path: Path) -> list[Case]:
    cases = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                raw["concepts"] = {
                    name: Concept(**values) for name, values in raw["concepts"].items()
                }
                cases.append(Case(**raw))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return cases


def write_cases(path: Path, cases) -> None:
    with path.open("w", encoding="utf-8") as file:
        for case in cases:
            file.write(json.dumps(asdict(case), allow_nan=False) + "\n")
