"""Human edit pairs and the corpora used for context transplants."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

ASPECTS = ("food", "service", "ambiance", "noise")

from .common import classify_edit, diff_texts, load_jsonl, single_word_substitutions
from .common import DATA


@dataclass
class EditPair:
    dataset: str
    split: str
    original_index: int
    edit_index: int
    original_id: str
    edit_id: str
    aspect: str | None
    goal: str | None
    human_effect: int | None
    original_text: str
    edited_text: str
    original_label: int
    edited_label: int
    original_concepts: list[int] | None
    edited_concepts: list[int] | None
    structure: str
    typology: str
    negation_added: bool
    negation_removed: bool
    intensifier_added: bool
    intensifier_removed: bool
    n_ops: int
    old_tokens: list[str]
    new_tokens: list[str]

    @property
    def key(self) -> str:
        return f"{self.dataset}:{self.split}:{self.original_id}:{self.edit_id}"


def _make_pair(dataset: str, split: str, oi: int, ei: int, o: dict, e: dict,
               aspect: str | None = None, goal: str | None = None) -> EditPair:
    cls = classify_edit(o["text"], e["text"])
    human_effect = int(e["label"]) - int(o["label"])
    return EditPair(
        dataset=dataset, split=split, original_index=oi, edit_index=ei,
        original_id=str((o.get("info") or {}).get("original_id", oi)),
        edit_id=str((e.get("info") or {}).get("id", ei)),
        aspect=aspect, goal=goal, human_effect=human_effect,
        original_text=o["text"], edited_text=e["text"],
        original_label=int(o["label"]), edited_label=int(e["label"]),
        original_concepts=o.get("concepts"), edited_concepts=e.get("concepts"),
        structure=cls["structure"], typology=cls["typology"],
        negation_added=cls["negation_added"], negation_removed=cls["negation_removed"],
        intensifier_added=cls["intensifier_added"], intensifier_removed=cls["intensifier_removed"],
        n_ops=cls["n_ops"], old_tokens=cls["old_tokens"], new_tokens=cls["new_tokens"],
    )


def load_cebab_pairs(splits: Iterable[str] = ("train", "test")) -> list[EditPair]:
    pairs: list[EditPair] = []
    for split in splits:
        rows = load_jsonl(DATA / "cebab" / f"{split}.jsonl")
        groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        for i, row in enumerate(rows):
            info = row.get("info") or {}
            groups[str(info.get("original_id"))].append((i, row))
        for oid, group in groups.items():
            originals = [(i, r) for i, r in group if (r.get("info") or {}).get("is_original")]
            if len(originals) != 1:
                continue
            oi, o = originals[0]
            for ei, e in group:
                if ei == oi or (e.get("info") or {}).get("is_original"):
                    continue
                info = e.get("info") or {}
                aspect, goal = info.get("edit_type"), info.get("edit_goal")
                if aspect not in ASPECTS:
                    continue
                if goal not in {"Positive", "Negative", "unknown"}:
                    continue
                pairs.append(_make_pair("cebab", split, oi, ei, o, e, aspect, goal))
    return pairs


def load_cad_pairs(splits: Iterable[str] = ("train", "dev", "test")) -> list[EditPair]:
    rows = load_jsonl(DATA / "imdb_cad" / "cad_pairs.jsonl")
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, row in enumerate(rows):
        info = row.get("info") or {}
        groups[str(info.get("pair_id"))].append((i, row))
    pairs: list[EditPair] = []
    for pid, group in groups.items():
        if len(group) != 2:
            continue
        originals = [(i, r) for i, r in group if (r.get("info") or {}).get("is_original")]
        if len(originals) != 1:
            continue
        oi, o = originals[0]
        ei, e = [(i, r) for i, r in group if i != oi][0]
        if (e.get("info") or {}).get("cad_split") not in splits:
            continue
        pairs.append(_make_pair("imdb_cad", "cad_pairs", oi, ei, o, e, None, "flip"))
    return pairs


@dataclass
class Corpus:
    texts: list[str]
    h: np.ndarray
    dataset: str
    source: str
    rows: list[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.texts)


def load_cebab_corpus(include_edits: bool = False) -> Corpus:
    """All CEBaB training + test texts (originals by default).

    This is the pool from which context-transplant carriers are drawn.  It is
    deliberately separate from the probe training split; the probe is trained
    on CEBaB train *originals* (or all train rows for the robustness check).
    """
    from .embed import embed_split

    texts: list[str] = []
    hs: list[np.ndarray] = []
    rows: list[dict] = []
    for split in ("train", "test"):
        data = embed_split("cebab", split)
        for i, row in enumerate(data["rows"]):
            if not include_edits and not (row.get("info") or {}).get("is_original"):
                continue
            texts.append(row["text"])
            hs.append(data["h"][i])
            rows.append(row)
    # Deduplicate exact duplicates, keeping the first occurrence.
    seen: set[str] = set()
    keep = []
    for i, t in enumerate(texts):
        if t in seen:
            continue
        seen.add(t)
        keep.append(i)
    return Corpus(texts=[texts[i] for i in keep], h=np.stack([hs[i] for i in keep]),
                  dataset="cebab", source="train+test originals", rows=[rows[i] for i in keep])


def lexical_pair_counts(pairs: Iterable[EditPair], min_count: int = 1) -> list[dict]:
    """Summarise single-token substitutions: ``good -> bad`` and friends."""
    counts: Counter[tuple[str, str]] = Counter()
    goals: dict[tuple[str, str], Counter] = defaultdict(Counter)
    aspects: dict[tuple[str, str], Counter] = defaultdict(Counter)
    examples: dict[tuple[str, str], EditPair] = {}
    for p in pairs:
        for src, tgt, _, _ in single_word_substitutions(p.original_text, p.edited_text):
            counts[(src, tgt)] += 1
            goals[(src, tgt)][p.goal] += 1
            aspects[(src, tgt)][p.aspect] += 1
            examples.setdefault((src, tgt), p)
    out = []
    for (src, tgt), n in counts.most_common():
        if n < min_count:
            continue
        out.append({
            "source": src, "target": tgt, "count": n,
            "goals": dict(goals[(src, tgt)]),
            "aspects": dict(aspects[(src, tgt)]),
            "example_original": examples[(src, tgt)].original_text,
            "example_edited": examples[(src, tgt)].edited_text,
        })
    return out
