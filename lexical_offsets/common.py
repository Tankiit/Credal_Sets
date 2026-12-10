"""Shared utilities for the lexical-offset experiments.

The unit of analysis is a *human edit*: an original text and a counterfactual
text produced by a human, together with the token-level change between them.
Everything downstream is a function of the frozen sentence representation
``h`` of the two texts.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "lexical"
CACHE = ROOT / "cache" / "lexical"
FIGURES = ROOT / "figures" / "lexical"
for _p in (RESULTS, CACHE, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Text / tokenisation
# --------------------------------------------------------------------------- #

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\w\s]")

NEGATORS = {
    "not", "n't", "never", "no", "none", "nothing", "nobody", "neither", "nor",
    "without", "hardly", "barely", "cannot", "can't", "don't", "doesn't", "didn't",
    "isn't", "wasn't", "weren't", "aren't", "couldn't", "wouldn't", "shouldn't",
    "won't", "ain't", "hasn't", "haven't", "hadn't",
}

INTENSIFIERS = {
    "very", "really", "quite", "so", "too", "extremely", "incredibly", "absolutely",
    "totally", "completely", "pretty", "rather", "somewhat", "slightly", "super",
    "highly", "especially", "particularly", "truly", "utterly", "awfully",
    "terribly", "most", "more", "less", "least", "exceptionally", "remarkably",
}

# A small seed lexicon, only used to name a substitution an *antonym* vs an
# arbitrary word substitution.  The experiments do not depend on its coverage:
# it is a descriptive label, and a data-driven lexicon is built alongside it.
SEED_POS = {
    "good", "great", "excellent", "amazing", "awesome", "fantastic", "wonderful",
    "delicious", "tasty", "friendly", "kind", "polite", "attentive", "helpful",
    "nice", "lovely", "beautiful", "pleasant", "perfect", "superb", "outstanding",
    "impressive", "enjoyable", "fun", "happy", "glad", "satisfied", "satisfying",
    "fresh", "clean", "quiet", "fast", "quick", "reasonable", "affordable",
    "generous", "authentic", "best", "better", "favorite", "favourite", "solid",
    "decent", "fine", "okay", "ok", "recommend", "recommended", "worth", "superior",
    "brilliant", "charming", "cozy", "romantic", "welcoming", "responsive",
    "knowledgeable", "professional", "accommodating", "tender", "juicy", "rich",
    "flavorful", "flavourful", "seasoned", "crispy", "warm", "comfortable",
}

SEED_NEG = {
    "bad", "terrible", "awful", "horrible", "poor", "worst", "worse", "disgusting",
    "inedible", "bland", "tasteless", "rude", "impolite", "unfriendly", "slow",
    "noisy", "loud", "dirty", "filthy", "unpleasant", "disappointing",
    "disappointed", "mediocre", "average", "boring", "dull", "confusing",
    "overpriced", "expensive", "cold", "stale", "soggy", "greasy", "burnt",
    "undercooked", "overcooked", "sour", "bitter", "salty", "unfriendly",
    "unhelpful", "inattentive", "unprofessional", "uncomfortable", "ugly",
    "unfortunate", "sad", "angry", "upset", "annoying", "frustrating", "meh",
    "lacking", "underwhelming", "underwhelmed", "forgettable", "predictable",
    "generic", "cheap", "cramped", "chaotic", "hectic", "unbearable", "worst",
    "sluggish", "silent", "deafening", "grumpy", "surly", "stale",
    "nasty", "gross", "yuck", "sucks", "sucked", "hate", "hated", "avoid",
}


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class DiffOp:
    tag: str                    # replace | insert | delete
    old_tokens: tuple[str, ...]
    new_tokens: tuple[str, ...]
    old_span: tuple[int, int]   # character span in the old text (None -> empty)
    new_span: tuple[int, int]   # character span in the new text


def diff_texts(old: str, new: str) -> list[DiffOp]:
    """Token-level diff with character spans, case-insensitive matching."""
    a = tokenize_with_spans(old)
    b = tokenize_with_spans(new)
    al = [t[0].lower() for t in a]
    bl = [t[0].lower() for t in b]
    import difflib

    sm = difflib.SequenceMatcher(None, al, bl, autojunk=False)
    ops: list[DiffOp] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old_span = (a[i1][1], a[i2 - 1][2]) if i1 < i2 else (a[i1][1] if i1 < len(a) else len(old),) * 2
        new_span = (b[j1][1], b[j2 - 1][2]) if j1 < j2 else (b[j1][1] if j1 < len(b) else len(new),) * 2
        ops.append(DiffOp(
            tag=tag,
            old_tokens=tuple(al[i1:i2]),
            new_tokens=tuple(bl[j1:j2]),
            old_span=old_span,
            new_span=new_span,
        ))
    return ops


def _set_change(old: Iterable[str], new: Iterable[str], vocabulary: set[str]) -> tuple[bool, bool]:
    old_v = [w for w in old if w in vocabulary]
    new_v = [w for w in new if w in vocabulary]
    return bool(new_v and not old_v), bool(old_v and not new_v)


def classify_edit(old: str, new: str) -> dict:
    """Structural + lexical label for one human edit.

    Returns a dict with
      structure : insert | delete | substitute_word | substitute_phrase | mixed
      typology  : negation | antonym | substitute_word | substitute_phrase | insert | delete | mixed
      negation_added / negation_removed
      intensifier_added / intensifier_removed
      n_ops, old_tokens, new_tokens
    """
    ops = diff_texts(old, new)
    tags = {op.tag for op in ops}
    old_tokens = [t for op in ops for t in op.old_tokens]
    new_tokens = [t for op in ops for t in op.new_tokens]

    if tags == {"insert"}:
        structure = "insert"
    elif tags == {"delete"}:
        structure = "delete"
    elif tags == {"replace"}:
        if all(len(op.old_tokens) == 1 and len(op.new_tokens) == 1 for op in ops):
            structure = "substitute_word"
        else:
            structure = "substitute_phrase"
    else:
        structure = "mixed"

    neg_added, neg_removed = _set_change(old_tokens, new_tokens, NEGATORS)
    int_added, int_removed = _set_change(old_tokens, new_tokens, INTENSIFIERS)

    # One categorical typology for the headline breakdown.  Negation wins when
    # the edit is otherwise small; large rewrites that happen to add a "not"
    # stay "mixed" so that the negation bucket is interpretable.
    if (neg_added or neg_removed) and len(ops) <= 2:
        typology = "negation"
    elif structure == "substitute_word":
        src, tgt = ops[0].old_tokens[0], ops[0].new_tokens[0]
        src_pos, src_neg = src in SEED_POS, src in SEED_NEG
        tgt_pos, tgt_neg = tgt in SEED_POS, tgt in SEED_NEG
        if (src_pos and tgt_neg) or (src_neg and tgt_pos):
            typology = "antonym"
        else:
            typology = "substitute_word"
    elif structure == "substitute_phrase":
        typology = "substitute_phrase"
    else:
        typology = structure
    return {
        "structure": structure,
        "typology": typology,
        "negation_added": neg_added,
        "negation_removed": neg_removed,
        "intensifier_added": int_added,
        "intensifier_removed": int_removed,
        "n_ops": len(ops),
        "old_tokens": old_tokens,
        "new_tokens": new_tokens,
    }


def single_word_substitutions(old: str, new: str) -> list[tuple[str, str, int, int]]:
    """Return (source, target, old_start, old_end) for 1-token substitutions."""
    out = []
    for op in diff_texts(old, new):
        if op.tag == "replace" and len(op.old_tokens) == 1 and len(op.new_tokens) == 1:
            src, tgt = op.old_tokens[0], op.new_tokens[0]
            if src.isalpha() and tgt.isalpha():
                out.append((src, tgt, op.old_span[0], op.old_span[1]))
    return out


def replace_span(text: str, start: int, end: int, replacement: str) -> str:
    return text[:start] + replacement + text[end:]


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 statistic=np.mean, seed: int = 0) -> tuple[float, float, float]:
    """Percentile bootstrap.  Returns (point, lo, hi)."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(x) == 0:
        return (float("nan"),) * 3
    point = float(statistic(x))
    if len(x) == 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boots = statistic(x[idx], axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000,
                          seed: int = 0) -> tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return (float("nan"),) * 3
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return float("nan")
    r = spearmanr(x[mask], y[mask]).statistic
    return float(r) if np.isfinite(r) else float("nan")


def cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled = math.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")


def normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #

def load_jsonl(path: Path | str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_json(path: Path | str, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o)} is not JSON serializable")


def write_csv(path: Path | str, rows: list[dict], columns: list[str] | None = None) -> None:
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    columns = columns or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def log(msg: str) -> None:
    print(msg, flush=True)
