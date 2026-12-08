"""Counterbalance endpoint order and recover canonical B-minus-A judgments."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path
from .items import read_jsonl, write_jsonl


def forms(items, folder, n, seed):
    if n < 3:
        raise ValueError("Use at least three reader forms")
    dest = Path(folder)
    dest.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    flips = [rng.randrange(2) for _ in items]
    for reader in range(n):
        rows = []
        for i, item in enumerate(items):
            a, b = ("a", "b") if (reader + flips[i]) % 2 == 0 else ("b", "a")
            rows.append(
                dict(
                    item_id=item["item_id"],
                    aspect=item["aspect"],
                    A=item[a],
                    B=item[b],
                    more_favorable="",
                    both_natural="",
                )
            )
        rng.shuffle(rows)
        with (dest / f"reader-{reader + 1}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def aggregate(items, paths):
    by_id = {i["item_id"]: i for i in items}
    votes = {key: [] for key in by_id}
    if len(set(map(Path.resolve, paths))) != len(paths):
        raise ValueError("Duplicate reader file")
    for path in paths:
        seen = set()
        with path.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                key = r["item_id"]
                item = by_id[key]
                if (
                    key in seen
                    or r["aspect"] != item["aspect"]
                    or {r["A"], r["B"]} != {item["a"], item["b"]}
                ):
                    raise ValueError(f"Duplicate or altered item in {path}: {key}")
                seen.add(key)
                vote, natural = (
                    r["more_favorable"].strip().upper(),
                    r["both_natural"].strip().lower(),
                )
                if vote not in {"A", "B", "TIE", "UNSURE"} or natural not in {
                    "yes",
                    "no",
                }:
                    raise ValueError(f"Missing/invalid answer in {path}: {key}")
                label = (
                    ("b" if r[vote] == item["b"] else "a")
                    if vote in {"A", "B"}
                    else vote.lower()
                )
                votes[key].append((label, natural))
        if seen != set(by_id):
            raise ValueError(f"Incomplete reader form: {path}")
    if len(paths) < 3:
        raise ValueError("Expected three or more independent reader files")
    result = []
    for key, entries in votes.items():
        counts = Counter(v for v, n in entries)
        natural = sum(n == "yes" for v, n in entries) > len(entries) / 2
        majority = next(
            (v for v in ("a", "b", "tie") if counts[v] > len(entries) / 2), "unresolved"
        )
        result.append(
            dict(
                item_id=key,
                fingerprint=by_id[key]["fingerprint"],
                votes=dict(counts),
                n_readers=len(entries),
                n_natural=sum(n == "yes" for v, n in entries),
                natural=natural,
                majority=majority,
            )
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("forms")
    f.add_argument("items")
    f.add_argument("folder")
    f.add_argument("--readers", type=int, default=3)
    f.add_argument("--seed", type=int, default=42)
    a = sp.add_parser("aggregate")
    a.add_argument("items")
    a.add_argument("out")
    a.add_argument("files", type=Path, nargs="+")
    args = p.parse_args()
    items = read_jsonl(args.items)
    if args.cmd == "forms":
        forms(items, args.folder, args.readers, args.seed)
    else:
        write_jsonl(args.out, aggregate(items, args.files))
