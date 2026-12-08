"""Held-out headline architecture tables at the prespecified mixing strength.

Per training checkpoint (run), in expected stars:

  mean |T|                     error of always predicting zero (scale for MAEs)
  mean |B-T|                   target-aspect transplant error (faithfulness)
  mean (|O-T| - |B-T|)         paired specificity advantage, computed within
                               each item before bootstrapping; positive favors
                               the target aspect over the other-aspect control
  mean |U-B|                   twin sensitivity across equivalent twins

T is the observed full-text effect, B and O the base model's target- and
other-aspect transplant estimates, U the twin's target-aspect estimate. Twin
seeds are averaged within each item; 95% intervals are cluster bootstraps over
source reviews (1,000 draws), as in lexical.report.
"""

import argparse
from pathlib import Path

import numpy as np

from .items import read_jsonl, write_jsonl
from .report import cluster_ci

METRICS = ("abs_t", "base_err", "spec_adv", "twin_sens")


def item_metrics(items, rows, mix=1.0, rotate=1.0):
    """run -> per-item metric lists, averaging twin seeds within each item."""
    seeds = {}
    for r in rows:
        if r["mix"] != mix or r["rotate"] != rotate:
            continue
        seeds.setdefault((r["run"], r["item_id"]), []).append(r)
    source_of = {r["item_id"]: r["source_id"] for r in items}
    out = {}
    for (run, item_id), group in sorted(seeds.items()):
        full = {g["full"] for g in group}
        base_t = {g["base"]["target"] for g in group}
        base_o = {g["base"]["other"] for g in group}
        if len(full) != 1 or len(base_t) != 1 or len(base_o) != 1:
            raise ValueError(f"Base quantities vary across seeds at {run}/{item_id}")
        metrics = out.setdefault(
            run, {m: [] for m in METRICS} | {"sources": set(), "twins": set()}
        )
        t, b, o = full.pop(), base_t.pop(), base_o.pop()
        metrics["abs_t"].append(abs(t))
        metrics["base_err"].append(abs(b - t))
        metrics["spec_adv"].append(abs(o - t) - abs(b - t))
        metrics["twin_sens"].append(
            np.mean([abs(g["twin"]["target"] - b) for g in group])
        )
        metrics["sources"].add(source_of[item_id])
        metrics["twins"].add(len(group))
    return out


def summarize(per_run, out_path=None, md_path=None):
    table = []
    for run, metrics in sorted(per_run.items()):
        row = dict(
            run=run,
            items=len(metrics["abs_t"]),
            sources=len(metrics["sources"]),
            twins=sorted(metrics["twins"]),
        )
        for m in METRICS:
            vals = np.asarray(metrics[m], dtype=float)
            lo, hi = cluster_ci(vals[:, None], metrics["sources"], 42)[0]
            row[m] = {"mean": float(vals.mean()), "ci95": [float(lo), float(hi)]}
        table.append(row)
    if out_path:
        write_jsonl(out_path, table)
    if md_path:
        lines = [
            "| run | items | mean &vert;T&vert; | target error &vert;B-T&vert; | "
            "specificity adv. | twin sens. &vert;U-B&vert; |",
            "|---|---|---|---|---|---|",
        ]
        for row in table:
            cells = [f"**{row['run']}**", str(row["items"])]
            for m in METRICS:
                cells.append(f"{row[m]['mean']:.3f} [{row[m]['ci95'][0]:.3f}, {row[m]['ci95'][1]:.3f}]")
            lines.append("| " + " | ".join(cells) + " |")
        Path(md_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items")
    p.add_argument("sweep")
    p.add_argument("out")
    p.add_argument("markdown")
    p.add_argument("--mix", type=float, default=1.0)
    p.add_argument("--rotate", type=float, default=1.0)
    return p.parse_args(argv)


def main(args):
    items = read_jsonl(args.items)
    item_fps = {r["item_id"]: r["fingerprint"] for r in items}
    rows = read_jsonl(args.sweep)
    for r in rows:
        if r["fingerprint"] != item_fps[r["item_id"]]:
            raise ValueError(f"Item mismatch at {r['item_id']}")
    table = summarize(
        item_metrics(items, rows, mix=args.mix, rotate=args.rotate),
        out_path=args.out,
        md_path=args.markdown,
    )
    return table


if __name__ == "__main__":
    main(parse_args())
