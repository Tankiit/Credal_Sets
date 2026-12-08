"""Context-free published ranks and a per-occurrence DIFFVEC-style intensity baseline."""

import argparse
from pathlib import Path
import torch
from torch.nn.functional import cosine_similarity
from transformers import AutoModel, AutoTokenizer
from .items import read_jsonl, write_jsonl

# The seed words never occur as target adjectives in the supplied pilot.
FRAMES = ["The garden is {}.", "I thought the painting was {}.", "It was a {} view."]
SEEDS = ("pretty", "gorgeous")
SCALES = (
    "wilkinson/gold_rankings/XXgood-bad.rankings",
    "wilkinson/gold_rankings/good-badXX.rankings",
    "crowd/gold_rankings/better-exceptionalXX.rankings",
    "crowd/gold_rankings/guaranteed-adequateXX.rankings",
    "crowd/gold_rankings/guaranteed-fittingXX.rankings",
)


def load_ranks(root, names):
    scales = {}
    for name in names:
        ranks = {}
        for line in (root / name).read_text().splitlines():
            if line.strip():
                rank, words = line.split("\t", 1)
                for w in words.split("||"):
                    ranks[w.strip().casefold()] = float(rank)
        scales[name] = ranks
    return scales


@torch.inference_mode()
def vectors(model, tok, examples, layer, batch_size):
    results = []
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        inp = tok(
            [t for t, start, end in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
            return_offsets_mapping=True,
        )
        offsets = inp.pop("offset_mapping")
        hidden = model(**inp, output_hidden_states=True).hidden_states[layer]
        for j, (_, start, end) in enumerate(batch):
            lo, hi = offsets[j].T
            use = (hi > start) & (lo < end) & (hi > lo)
            if not use.any() or lo[use].min() != start or hi[use].max() != end:
                raise ValueError(f"Target span truncated or misaligned: {batch[j]}")
            results.append(hidden[j, use].mean(0))
    return torch.stack(results)


def main(args):
    items = read_jsonl(args.items)
    ranks = load_ranks(args.scales, args.rank_files)
    tok = AutoTokenizer.from_pretrained(args.encoder, use_fast=True)
    model = AutoModel.from_pretrained(args.encoder).eval()
    seed_examples = []
    for frame in FRAMES:
        for word in SEEDS:
            start = frame.index("{}")
            seed_examples.append((frame.format(word), start, start + len(word)))
    seeds = vectors(model, tok, seed_examples, args.layer, args.batch_size)
    direction = (seeds[1::2] - seeds[::2]).mean(0, keepdim=True)
    examples = []
    for r in items:
        for k in ("a", "b"):
            word = r["word_" + k]
            if word.casefold() in SEEDS:
                raise ValueError("DIFFVEC seed overlaps with an evaluation endpoint")
            examples.append((r[k], r["start"], r["start"] + len(word)))
    embs = vectors(model, tok, examples, args.layer, args.batch_size)
    intensity = cosine_similarity(embs, direction)
    rows = []
    for i, r in enumerate(items):
        a, b = r["word_a"].casefold(), r["word_b"].casefold()
        orientation = 1 if r["polarity"] == "pos" else -1
        votes = {
            name: orientation * ((scale[b] > scale[a]) - (scale[b] < scale[a]))
            for name, scale in ranks.items()
            if a in scale and b in scale
        }
        unique = set(votes.values())
        rows.append(
            dict(
                item_id=r["item_id"],
                fingerprint=r["fingerprint"],
                encoder=args.encoder,
                layer=args.layer,
                diffvec=float(orientation * (intensity[2 * i + 1] - intensity[2 * i])),
                rank=next(iter(unique)) if len(unique) == 1 else None,
                rank_status="uncovered"
                if not votes
                else "covered"
                if len(unique) == 1
                else "conflict",
                rank_sources=votes,
            )
        )
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items")
    p.add_argument("out")
    p.add_argument(
        "--scales", required=True, type=Path, help="Path to scalar_adjs/data"
    )
    p.add_argument("--encoder", default="sentence-transformers/all-mpnet-base-v2")
    p.add_argument("--layer", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rank-files", nargs="+", default=SCALES)
    main(p.parse_args())
