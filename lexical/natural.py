"""Human-authored single-adjective CEBaB edits: fixed filter, funnel, item rows.

Expansion cohort (data not shipped; see the freeze note below): twin
interventions on natural edits, referenced against the classifier's observed
full-text effect. The filter is applied before any model outcome is computed,
and every stage's count is reported. Pairs keep the original and edited texts
intact; per-endpoint aspect polarity comes from each CEBaB record's own
annotation so that polarity reversals (good -> bad) receive a nonzero median
overwrite contrast. Self-contained: the token diff and seed lexicons are
vendored from the lexical_offsets line of work so this module imports nothing
outside the committed tree.
"""

import argparse
import difflib
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from concept_datasets import load_split
from .baselines import SCALES
from .items import read_jsonl, write_jsonl

FOOD_SERVICE = {"food", "service"}
# Extension to the published + seed lexicon, frozen before any model outcome:
# unambiguous adjectives among the rejected single-token candidate endpoints of
# the directional test edits (reviewed 2026-12-08). "mediocore" is the human
# editor's misspelling of "mediocre" and is kept text-intact.
EXTENSION_ADJECTIVES = {
    "special",
    "amicable",
    "inauthentic",
    "spoiled",
    "fabulous",
    "mediocore",
}
CONCEPT_NAMES = [
    "food_pos",
    "food_neg",
    "service_pos",
    "service_neg",
    "ambiance_pos",
    "ambiance_neg",
    "noise_pos",
    "noise_neg",
]
# Words never used as evaluation endpoints by lexical.baselines (its DIFFVEC
# seeds); same-polarity rows overlapping these cannot enter the baselines run.
DIFFVEC_SEEDS = {"pretty", "gorgeous"}
# Vendored from the lexical_offsets line of work (common.py): restaurant-review
# evaluative-adjective seed lists and the token-level diff used for edit
# structure. Kept verbatim so the funnel applies the same criteria.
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
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?|[^\w\s]")


def tokenize_with_spans(text):
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class DiffOp:
    tag: str
    old_tokens: tuple
    new_tokens: tuple
    old_span: tuple
    new_span: tuple


def diff_texts(old, new):
    """Token-level diff with character spans, case-insensitive matching."""
    a = tokenize_with_spans(old)
    b = tokenize_with_spans(new)
    al = [t[0].lower() for t in a]
    bl = [t[0].lower() for t in b]
    sm = difflib.SequenceMatcher(None, al, bl, autojunk=False)
    ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old_span = (a[i1][1], a[i2 - 1][2]) if i1 < i2 else (
            a[i1][1] if i1 < len(a) else len(old)
        ,) * 2
        new_span = (b[j1][1], b[j2 - 1][2]) if j1 < j2 else (
            b[j1][1] if j1 < len(b) else len(new)
        ,) * 2
        ops.append(
            DiffOp(
                tag=tag,
                old_tokens=tuple(al[i1:i2]),
                new_tokens=tuple(bl[j1:j2]),
                old_span=old_span,
                new_span=new_span,
            )
        )
    return ops


ASPECTS = ("food", "service", "ambiance", "noise")


@dataclass(frozen=True)
class NaturalPair:
    edit_id: str
    original_id: str
    aspect: str
    goal: str
    original_text: str
    edited_text: str
    original_label: int
    edited_label: int
    original_concepts: list[int]
    edited_concepts: list[int]


def load_directional_pairs(split="test"):
    """Directional edits: any of the 4 aspects, goal Positive/Negative.

    Same pairing criteria as the parent workspace's cebab_edits.load_edit_pairs
    and lexical_offsets.pairs.load_cebab_pairs: one original per original_id
    group; edit rows with edit_type naming an aspect and a directional goal.
    """
    records = load_split("cebab", split)
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(str(record["info"]["original_id"]), []).append((index, record))
    pairs = []
    for original_id, group in groups.items():
        originals = [(i, r) for i, r in group if r["info"]["is_original"]]
        if len(originals) != 1:
            continue
        oi, original = originals[0]
        for ei, edited in group:
            if ei == oi or edited["info"]["is_original"]:
                continue
            aspect, goal = edited["info"]["edit_type"], edited["info"]["edit_goal"]
            if aspect not in ASPECTS or goal not in {"Positive", "Negative"}:
                continue
            pairs.append(
                NaturalPair(
                    edit_id=str(edited["info"]["id"]),
                    original_id=original_id,
                    aspect=aspect,
                    goal=goal,
                    original_text=original["text"],
                    edited_text=edited["text"],
                    original_label=int(original["label"]),
                    edited_label=int(edited["label"]),
                    original_concepts=list(original["concepts"]),
                    edited_concepts=list(edited["concepts"]),
                )
            )
    return pairs


def load_adjective_lexicon(scales_root):
    """Fixed adjective lexicon: published scalar resources + repo seed lists."""
    published = set()
    for path in Path(scales_root).rglob("*.rankings"):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                for word in line.split("\t", 1)[1].split("||"):
                    published.add(word.strip().casefold())
    return published | {w.casefold() for w in (SEED_POS | SEED_NEG | EXTENSION_ADJECTIVES)}


def scale_votes(word_a, word_b, polarity, scales):
    """Published-order votes for one pair, oriented by polarity. Mirrors
    lexical.baselines: higher rank = more favorable within each file."""
    orientation = 1 if polarity == "pos" else -1
    votes = {}
    for name, scale in scales.items():
        if word_a in scale and word_b in scale:
            votes[name] = orientation * (
                (scale[word_b] > scale[word_a]) - (scale[word_b] < scale[word_a])
            )
    return votes


def endpoint_polarity(concepts, aspect):
    """pos/neg from one CEBaB record's own annotation, None if unannotated."""
    flags = dict(zip(CONCEPT_NAMES, concepts))
    pos, neg = flags.get(f"{aspect}_pos") == 1, flags.get(f"{aspect}_neg") == 1
    if pos != neg:
        return "pos" if pos else "neg"
    return None


def funnel_pair(candidate, lexicon, scales, exclude_sources, split="test"):
    """Run one candidate through the fixed filter; return stage + item row.

    Stages, in order: excluded_source, single_token, adjective_endpoints,
    aspect_scope, annotated_both. Survivors get edit_class reversal or
    same_polarity, plus scale_covered for same-polarity pairs.
    """
    if candidate.original_id in exclude_sources:
        return {"stage": "excluded_source", "item": None}
    ops = diff_texts(candidate.original_text, candidate.edited_text)
    replacements = [
        op
        for op in ops
        if op.tag == "replace"
        and len(op.old_tokens) == 1
        and len(op.new_tokens) == 1
    ]
    if len(ops) != 1 or len(replacements) != 1:
        return {"stage": "single_token", "item": None}
    op = replacements[0]
    src = candidate.original_text[op.old_span[0] : op.old_span[1]]
    tgt = candidate.edited_text[op.new_span[0] : op.new_span[1]]
    if not (src.isalpha() and tgt.isalpha()):
        return {"stage": "single_token", "item": None}
    if src.casefold() not in lexicon or tgt.casefold() not in lexicon:
        return {"stage": "adjective_endpoints", "item": None}
    if candidate.aspect not in FOOD_SERVICE:
        return {"stage": "aspect_scope", "item": None}
    polarity_a = endpoint_polarity(candidate.original_concepts, candidate.aspect)
    polarity_b = endpoint_polarity(candidate.edited_concepts, candidate.aspect)
    if polarity_a is None or polarity_b is None:
        return {"stage": "annotated_both", "item": None}
    edit_class = "reversal" if polarity_a != polarity_b else "same_polarity"
    polarity = polarity_a
    votes = scale_votes(src.casefold(), tgt.casefold(), polarity, scales)
    row = dict(
        item_id=f"nat-{candidate.edit_id}",
        fingerprint=hashlib.sha256(
            (
                candidate.original_text
                + "\0"
                + candidate.edited_text
                + "\0"
                + candidate.aspect
            ).encode()
        ).hexdigest(),
        source_id=candidate.original_id,
        family="-".join(sorted([src.casefold(), tgt.casefold()])),
        aspect=candidate.aspect,
        polarity=polarity,
        polarity_a=polarity_a,
        polarity_b=polarity_b,
        label_a=candidate.original_label,
        label_b=candidate.edited_label,
        goal=candidate.goal,
        start=op.old_span[0],
        end=op.old_span[1],
        anchor=src,
        word_a=src,
        word_b=tgt,
        a=candidate.original_text,
        b=candidate.edited_text,
        split=split,
        edit_class=edit_class,
        scale_covered=edit_class == "same_polarity" and len(set(votes.values())) == 1,
        rank_votes=votes,
    )
    return {"stage": None, "item": row}


def build_cohort(split, lexicon, scales, exclude_sources):
    """Funnel every directional edit; return (item rows, funnel Counter dict)."""
    from collections import Counter

    funnel = Counter()
    rows = []
    for candidate in load_directional_pairs(split):
        record = funnel_pair(candidate, lexicon, scales, exclude_sources, split=split)
        funnel[record["stage"] or "eligible"] += 1
        if record["item"] is not None:
            rows.append(record["item"])
    return rows, dict(funnel)


def summarize(rows, funnel):
    same = [r for r in rows if r["edit_class"] == "same_polarity"]
    return dict(
        funnel=funnel,
        eligible=len(rows),
        reversal=sum(1 for r in rows if r["edit_class"] == "reversal"),
        same_polarity=len(same),
        same_polarity_covered=sum(1 for r in same if r["scale_covered"]),
        same_polarity_baselined=sum(
            1
            for r in same
            if r["scale_covered"]
            and not ({r["word_a"].casefold(), r["word_b"].casefold()} & DIFFVEC_SEEDS)
        ),
        sources=len({r["source_id"] for r in rows}),
        families=len({r["family"] for r in rows}),
    )


def write_items(path, rows):
    write_jsonl(path, rows)


def main(args):
    lexicon = load_adjective_lexicon(args.scales)
    from .baselines import load_ranks

    scales = load_ranks(Path(args.scales), SCALES)
    exclude = set(args.exclude)
    rows, funnel = build_cohort(args.split, lexicon, scales, exclude)
    write_jsonl(args.out, rows)
    summary = summarize(rows, funnel)
    print(json.dumps(summary, indent=1))
    if args.report:
        Path(args.report).write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8"
        )
    for row in rows:
        print(
            f"{row['item_id']:16s} {row['source_id']:>6s} {row['aspect']:7s} "
            f"{row['goal'][:4]:4s} {row['edit_class']:12s} "
            f"cov={int(row['scale_covered'])} {row['anchor']}->{row['word_b']}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--split", default="test")
    p.add_argument("--scales", default="scalar_adjs/data")
    p.add_argument("--exclude", nargs="*", default=["2084"])
    p.add_argument("--report", help="Optional path for the funnel summary JSON")
    main(p.parse_args())
