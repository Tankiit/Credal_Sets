"""Deterministically author held-out lexical test manifests from CEBaB originals.

The pilot manifest (pilot.csv) was hand-authored. This module applies a frozen,
pre-specified selection rule so test manifests are reproducible without human
authoring: each family keeps the pair, aspect and polarity it had in the pilot;
a review enters a family's pool when its annotation carries the family polarity
for that aspect (uniquely, or resolved by the aspect noun lexicon when both
aspects match); the edit anchors on the earliest occurrence of a polarity-
consistent pilot anchor adjective (the family's endpoints included). One review
yields at most one item per cohort, orientation counterbalances which endpoint
is word_a, and a seeded RNG makes any manifest reproducible.
"""

import argparse
import csv
import random
import re
from pathlib import Path

from concept_datasets import load_meta, load_split
from .items import read_jsonl

# Frozen aspect lexicons used to resolve reviews annotated with both polarities.
FOOD_NOUNS = (
    r"food|meal|dish|menu|dessert|appetizer|entree|cuisine|pizza|pasta|sushi|"
    r"burger|breakfast|lunch|dinner|coffee|drink|wine|beer|cheese|salad|soup|"
    r"sandwich|steak|seafood|noodle|rice|taste|flavor|portions?|fries"
)
SERVICE_NOUNS = (
    r"service|staff|waiter|waitress|server|bartender|manager|hostess|"
    r"attentive|friendly|prompt|rude|slow|busy|orders?|delivery|table"
)
SENT_SPLIT = re.compile(r"[.!?]+")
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
MANIFEST_HEADER = [
    "source_id",
    "start",
    "end",
    "anchor",
    "word_a",
    "word_b",
    "aspect",
    "polarity",
    "family",
]
# Distinct anchor adjectives of lexical/pilot.csv (`cut -d, -f4 pilot.csv | sort -u`),
# split by polarity. Edit positions may hold any adjective of the family's own
# polarity class (plus the family's endpoints), matching the pilot, whose anchors
# never crossed polarity and in 9/30 pairs lay outside the pair.
ANCHOR_POSITIVE = ["delicious", "excellent", "good", "great"]
ANCHOR_NEGATIVE = ["bad", "horrible", "mediocre", "poor", "terrible"]


def sentence_aspect(text, start, end):
    """food/service if exactly one lexicon appears in the anchor's sentence."""
    spans = []
    pos = 0
    for m in SENT_SPLIT.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    for lo, hi in spans:
        if lo <= start < hi:
            segment = text[lo:hi]
            food = re.search(rf"\b(?:{FOOD_NOUNS})\b", segment, re.IGNORECASE)
            service = re.search(rf"\b(?:{SERVICE_NOUNS})\b", segment, re.IGNORECASE)
            if bool(food) != bool(service):
                return "food" if food else "service"
            return None
    return None


def find_anchor(text, words):
    """Case-insensitive word-boundary match of whichever candidate occurs first
    in the text (ties keep the caller's word order)."""
    best = None
    for word in words:
        m = re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE)
        if m and (best is None or m.start() < best[1]):
            best = (text[m.start() : m.end()], m.start(), m.end())
    return best


def eligible(rows, words, aspect, polarity, exclude, held_out):
    """Pool entries: family aspect annotated, a polarity-consistent anchor
    present, id fresh.

    Anchoring uses the family's own words plus the matching pilot polarity
    class, earliest text occurrence first — pilot anchors never cross polarity,
    and a fallback would yield stimuli like "Food is rude." or double
    negations, so reviews without a consistent anchor are skipped.
    """
    anchor_words = (ANCHOR_POSITIVE if polarity == "pos" else ANCHOR_NEGATIVE) + list(words)
    pool = []
    for row in rows:
        source = row["info"]["original_id"]
        if source in exclude or source in held_out:
            continue
        concepts = dict(zip(CONCEPT_NAMES, row["concepts"]))
        matching = [
            a for a in ("food", "service") if concepts[f"{a}_{polarity}"] == 1
        ]
        if aspect not in matching:
            continue
        found = find_anchor(row["text"], anchor_words)
        if not found:
            continue
        anchor, start, end = found
        if len(matching) == 2 and sentence_aspect(row["text"], start, end) != aspect:
            continue
        pool.append(
            dict(
                source_id=source,
                aspect=aspect,
                anchor=anchor,
                start=start,
                end=end,
            )
        )
    return pool


def assign(families, rows, per_family, seed, exclude, held_out):
    """Pick up to per_family fresh contexts per family; counterbalance orientation.

    Families fill min(per_family, pool) contexts — splits smaller than the test
    split may not hold three fresh reviews per family; zero eligible reviews is
    still an error.
    """
    pools = {
        name: eligible(rows, (w1, w2), aspect, pol, exclude, held_out)
        for name, (w1, w2, aspect, pol) in families.items()
    }
    rng_seed = seed
    used = set()
    chosen = []
    for name in sorted(pools, key=lambda n: (len(pools[n]), n)):
        order = list(pools[name])
        rng = random.Random(rng_seed)
        rng.shuffle(order)
        rng_seed += 1
        taken = 0
        for entry in order:
            if taken == per_family:
                break
            if entry["source_id"] in used:
                continue
            used.add(entry["source_id"])
            w1, w2, aspect, polarity = families[name]
            a_is_first = taken % 2 == 0
            chosen.append(
                dict(
                    entry,
                    family=name,
                    polarity=polarity,
                    context=taken,
                    word_a_is_first=a_is_first,
                    word_a=w1 if a_is_first else w2,
                    word_b=w2 if a_is_first else w1,
                )
            )
            taken += 1
        if taken == 0:
            raise ValueError(f"Family {name} has no eligible reviews")
    return chosen


def family_specs(path):
    """family -> (word_a, word_b, aspect, polarity) from an authored manifest CSV."""
    specs = {}
    with open(path, newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            quad = (record["word_a"], record["word_b"], record["aspect"], record["polarity"])
            if record["family"] in specs:
                if specs[record["family"]][2:] != quad[2:]:
                    raise ValueError(f"Family {record['family']} mixes aspect/polarity")
            else:
                specs[record["family"]] = quad
    return specs


def parse_specs(specs):
    """Parse 'family=word_a,word_b,aspect,polarity' strings."""
    families = {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        word_a, word_b, aspect, polarity = rest.split(",")
        if aspect not in {"food", "service"} or polarity not in {"pos", "neg"}:
            raise ValueError(f"Bad aspect/polarity in {spec}")
        families[name] = (word_a, word_b, aspect, polarity)
    return families


def check_held_out(sources, families, words, files):
    """Raise if any non-empty provided set intersects the earlier cohort items."""
    old_sources, old_families, old_words = set(), set(), set()
    for path in files:
        for row in read_jsonl(path):
            old_sources.add(row["source_id"])
            old_families.add(row["family"])
            old_words.update(row[k].casefold() for k in ("word_a", "word_b"))
    for label, new, old in (
        ("source", sources, old_sources),
        ("family", families, old_families),
        ("endpoint form", words, old_words),
    ):
        if new and new & old:
            raise ValueError(f"Overlapping {label}: {sorted(new & old)}")


def write_manifest(path, chosen):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_HEADER)
        for entry in chosen:
            writer.writerow(
                [
                    entry["source_id"],
                    entry["start"],
                    entry["end"],
                    entry["anchor"],
                    entry["word_a"],
                    entry["word_b"],
                    entry["aspect"],
                    entry["polarity"],
                    entry["family"],
                ]
            )


def main(args):
    if load_meta("cebab")["concept_names"] != CONCEPT_NAMES:
        raise ValueError("Concept inventory changed; refreeze CONCEPT_NAMES")
    originals = [
        r for r in load_split("cebab", args.split) if r["info"]["is_original"]
    ]
    families = (
        family_specs(args.families_from)
        if args.families_from
        else parse_specs(args.families)
    )
    held_out = set()
    for path in args.held_out_from:
        held_out.update(r["source_id"] for r in read_jsonl(path))
    exclude = set(args.exclude) | held_out
    chosen = assign(
        families, originals, args.per_family, args.seed, exclude, held_out=set()
    )
    check_held_out(
        {c["source_id"] for c in chosen},
        set(families) if args.check_families else set(),
        {c[k].casefold() for c in chosen for k in ("word_a", "word_b")}
        if args.check_families
        else set(),
        args.held_out_from,
    )
    write_manifest(args.out, chosen)
    print(f"wrote {len(chosen)} items to {args.out}")
    fills = {
        name: sum(1 for c in chosen if c["family"] == name) for name in sorted(families)
    }
    print("contexts per family (target {}): {}".format(
        args.per_family,
        ", ".join(f"{n}={fills[n]}" for n in sorted(families)),
    ))
    for name in sorted(families):
        for c in sorted(
            (c for c in chosen if c["family"] == name), key=lambda c: c["context"]
        ):
            print(
                f"{name:22s} {c['aspect']:7s} {c['polarity']} {c['source_id']:>6s} "
                f"{c['start']:>4d} {c['anchor']:<12s} a={c['word_a']:<12s} b={c['word_b']}"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--per-family", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--families-from", type=Path, help="Reuse pairs from an authored CSV")
    g.add_argument("--families", nargs="+", help="family=word_a,word_b,polarity specs")
    p.add_argument("--held-out-from", type=Path, nargs="*", default=[])
    p.add_argument(
        "--check-families",
        action="store_true",
        help="Also require family/endpoint-form disjointness vs --held-out-from",
    )
    p.add_argument("--exclude", nargs="*", default=[], help="Original ids to skip")
    main(p.parse_args())
