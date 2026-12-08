"""Build and validate lexical pairs from original records in the repository's CEBaB split."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from concept_datasets import load_split


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(
        json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
    )
    path.write_text(data, encoding="utf-8")


def build(spec, split):
    originals = {
        str(r["info"]["original_id"]): r["text"]
        for r in load_split("cebab", split)
        if r["info"]["is_original"]
    }
    rows = []
    with open(spec, newline="", encoding="utf-8") as f:
        for record in csv.DictReader(f):
            text = originals[record["source_id"]]
            start, end = int(record["start"]), int(record["end"])
            if (
                not (0 <= start < end <= len(text))
                or text[start:end] != record["anchor"]
            ):
                raise ValueError(f"Stale character span in {record}")
            if record["aspect"] not in {"food", "service"} or record[
                "polarity"
            ] not in {"pos", "neg"}:
                raise ValueError(f"Invalid aspect/polarity in {record}")
            if not all(record[k].isalpha() for k in ("word_a", "word_b", "anchor")):
                raise ValueError(f"Expected single alphabetic adjectives in {record}")
            if (start and text[start - 1].isalnum()) or (
                end < len(text) and text[end].isalnum()
            ):
                raise ValueError(f"Span cuts through a word in {record}")
            if record["word_a"].casefold() == record["word_b"].casefold():
                raise ValueError(f"Identical endpoints in {record}")
            row = dict(record, start=start, end=end, split=split)
            for key in ("a", "b"):
                word = record["word_" + key]
                row[key] = text[:start] + word + text[end:]
            row["item_id"] = (
                f"{split}-{record['source_id']}-{start}-{record['word_a']}-{record['word_b']}"
            )
            row["fingerprint"] = hashlib.sha256(
                (row["a"] + "\0" + row["b"] + "\0" + row["aspect"]).encode()
            ).hexdigest()
            rows.append(row)
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError("Empty manifest or duplicate item IDs")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec")
    p.add_argument("output")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument(
        "--held-out-from",
        help="Earlier items.jsonl; require source, family and endpoint-lemma disjointness",
    )
    args = p.parse_args()
    items = build(args.spec, args.split)
    if args.held_out_from:
        old = read_jsonl(args.held_out_from)
        for key in ("source_id", "family"):
            if {r[key] for r in items} & {r[key] for r in old}:
                p.error(f"Overlapping {key}")

        def words(rows):
            return {r[k].casefold() for r in rows for k in ("word_a", "word_b")}

        if words(old) & words(items):
            p.error("Overlapping adjective forms")
    write_jsonl(args.output, items)
