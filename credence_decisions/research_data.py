"""Load WiCE and ChaosNLI from their published JSONL files."""

from dataclasses import dataclass
import json
from pathlib import Path


WICE_LABELS = ("not_supported", "partially_supported", "supported")
NLI_LABELS = ("e", "n", "c")


def jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for index, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{index}: {error}") from error


@dataclass(frozen=True)
class Subclaim:
    text: str
    label: int
    evidence_sets: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Claim:
    id: str
    label: int
    evidence: tuple[str, ...]
    subclaims: tuple[Subclaim, ...]


def load_wice(root: Path, split: str) -> list[Claim]:
    source = root / "data" / "entailment_retrieval"
    parents = {row["meta"]["id"]: row for row in jsonl(source / "claim" / f"{split}.jsonl")}
    parts = {key: {} for key in parents}
    for row in jsonl(source / "subclaim" / f"{split}.jsonl"):
        parent, index = row["meta"]["id"].rsplit("-", 1)
        slots = parts[parent]
        position = int(index)
        if position in slots:
            raise ValueError(f"Duplicate WiCE subclaim {parent}-{index}")
        evidence = parents[parent]["evidence"]
        if row["evidence"] != evidence:
            raise ValueError(f"WiCE subclaim evidence differs from its parent {parent}")
        sets = tuple(tuple(items) for items in row["supporting_sentences"])
        if any(not isinstance(i, int) or not 0 <= i < len(evidence) for items in sets for i in items):
            raise ValueError(f"Invalid evidence index in {parent}-{index}")
        slots[position] = Subclaim(row["claim"], WICE_LABELS.index(row["label"]), sets)
    claims = []
    for key, row in parents.items():
        if not parts[key]:
            raise ValueError(f"Missing WiCE subclaims for {key}")
        ordered = tuple(parts[key][i] for i in sorted(parts[key]))
        claims.append(Claim(key, WICE_LABELS.index(row["label"]), tuple(row["evidence"]), ordered))
    return claims


@dataclass(frozen=True)
class NLIExample:
    id: str
    premise: str
    hypothesis: str
    votes: tuple[int, ...]

    @property
    def group(self):
        return " ".join(self.premise.casefold().split())


def load_chaosnli(path: Path) -> list[NLIExample]:
    cases = []
    seen = set()
    for row in jsonl(path):
        source = row["example"]
        counts = row["label_count"]
        if len(counts) != 3 or any(not isinstance(x, int) or x < 0 for x in counts) or sum(counts) < 2:
            raise ValueError(f"Invalid ChaosNLI label counts for {row['uid']}")
        uid = str(row["uid"])
        if uid in seen:
            raise ValueError(f"Duplicate ChaosNLI example {uid}")
        seen.add(uid)
        for label, count in zip(NLI_LABELS, counts, strict=True):
            if count != row["label_counter"].get(label, 0):
                raise ValueError(f"Unexpected ChaosNLI class order for {uid}")
        cases.append(NLIExample(uid, source["premise"], source["hypothesis"], tuple(counts)))
    return cases
