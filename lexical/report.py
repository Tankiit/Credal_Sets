"""Summarize paired results and draw the prespecified model/twin figure."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .items import read_jsonl, write_jsonl


def keyed(path, fingerprints):
    rows = read_jsonl(path)
    mapping = {r["item_id"]: r for r in rows}
    if (
        len(mapping) != len(rows)
        or {k: r["fingerprint"] for k, r in mapping.items()} != fingerprints
    ):
        raise ValueError(f"Item mismatch in {path}")
    return mapping


def cluster_ci(values, ids, seed):
    groups = defaultdict(list)
    for v, i in zip(values, ids, strict=True):
        groups[i].append(v)
    v = np.asarray([np.sum(g, axis=0) for g in groups.values()])
    size = np.array([len(g) for g in groups.values()])
    sample = np.random.default_rng(seed).integers(len(v), size=(1000, len(v)))
    means = v[sample].sum(axis=1) / size[sample].sum(axis=1)[:, None]
    return np.quantile(means, [0.025, 0.975], axis=0).T.tolist()


def main(args):
    items = read_jsonl(args.items)
    fingerprints = {r["item_id"]: r["fingerprint"] for r in items}
    by_id = {r["item_id"]: r for r in items}
    rows = read_jsonl(args.twins)
    configs = defaultdict(dict)
    for r in rows:
        key = r["item_id"]
        cfg = (r["run"], r["mix"], r["rotate"], r["twin_seed"])
        if r["fingerprint"] != fingerprints[key] or key in configs[cfg]:
            raise ValueError("Invalid twin results")
        configs[cfg][key] = r
    if not configs or any(set(g) != set(fingerprints) for g in configs.values()):
        raise ValueError("Every configuration must cover the entire manifest")
    groups = defaultdict(list)
    for (run, mix, rot, seed), g in configs.items():
        groups[run, mix, rot].append(g)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = []
    for (run, mix, rotate), twins in sorted(groups.items()):
        for method in next(iter(twins[0].values()))["base"]:
            vals = []
            sources = []
            for key in fingerprints:
                estimates = []
                for twin in twins:
                    r = twin[key]
                    t = r["full"]
                    b = r["base"][method]
                    u = r["twin"][method]
                    estimates.append([abs(b - t), abs(u - t), abs(u - b)])
                vals.append(np.mean(estimates, axis=0))
                sources.append(r["source_id"])
            means = np.mean(vals, axis=0)
            intervals = cluster_ci(vals, sources, 42)
            metrics = {
                n: {"mean": float(m), "ci95": ci}
                for n, m, ci in zip(
                    ("base_mae", "twin_mae", "abs_twin_gap"),
                    means,
                    intervals,
                    strict=True,
                )
            }
            stats.append(
                dict(
                    run=run,
                    mix=mix,
                    rotate=rotate,
                    method=method,
                    items=len(vals),
                    sources=len(set(sources)),
                    twins=len(twins),
                    **metrics,
                )
            )
    write_jsonl(out / "architecture.jsonl", stats)
    if args.votes:
        if not args.baselines:
            raise ValueError("--votes needs --baselines")
        human = keyed(args.votes, fingerprints)
        baseline = keyed(args.baselines, fingerprints)
        lexical = []
        votes_summary = Counter()
        family_orders = defaultdict(Counter)
        for k, r in human.items():
            votes_summary[(r["natural"], r["majority"])] += 1
            if r["natural"] and r["majority"] != "unresolved":
                item = by_id[k]
                order = r["majority"]
                preferred = (
                    item["word_" + order].casefold() if order in ("a", "b") else "tie"
                )
                family_orders[
                    tuple(
                        sorted([item["word_a"].casefold(), item["word_b"].casefold()])
                    )
                ][preferred] += 1
        write_jsonl(
            out / "reader_summary.jsonl",
            [dict(natural=k[0], majority=k[1], n=v) for k, v in votes_summary.items()],
        )
        write_jsonl(
            out / "context_orders.jsonl",
            [dict(pair=list(k), preferences=v) for k, v in family_orders.items()],
        )
        for run in sorted({cfg[0] for cfg in configs}):
            run_scores = next(g for cfg, g in configs.items() if cfg[0] == run)
            for subset in ("all", "common_rank_coverage"):
                for method in ("rank", "diffvec", "aspect_score", "full"):
                    counts = Counter()
                    for k, h in human.items():
                        if not h["natural"] or h["majority"] not in ("a", "b"):
                            continue
                        if (
                            subset == "common_rank_coverage"
                            and baseline[k]["rank"] is None
                        ):
                            continue
                        counts["eligible"] += 1
                        score = (
                            baseline[k]
                            if method in ("rank", "diffvec")
                            else run_scores[k]
                        )[method]
                        if score is None:
                            counts["uncovered"] += 1
                            continue
                        sign = 0 if abs(score) <= args.tie_tol else np.sign(score)
                        expected = 1 if h["majority"] == "b" else -1
                        counts[
                            "tie"
                            if sign == 0
                            else "agree"
                            if sign == expected
                            else "reverse"
                        ] += 1
                    lexical.append(
                        dict(
                            run=run,
                            subset=subset,
                            method=method,
                            **{
                                k: counts[k]
                                for k in (
                                    "eligible",
                                    "uncovered",
                                    "agree",
                                    "reverse",
                                    "tie",
                                )
                            },
                        )
                    )
        write_jsonl(out / "lexical.jsonl", lexical)
    # Fixed by command-line settings before looking at outcomes.
    import matplotlib.pyplot as plt

    run = args.figure_run or sorted({c[0] for c in configs})[0]
    group = configs.get((run, args.figure_mix, args.figure_rotate, args.figure_seed))
    if group is None:
        raise ValueError("Requested figure configuration missing")
    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    for asp, color in (("food", "#247882"), ("service", "#a75c36")):
        subset = [r for r in group.values() if r["aspect"] == asp]
        if not subset:
            continue
        x = [r["full"] for r in subset]
        b = [r["base"]["target"] for r in subset]
        u = [r["twin"]["target"] for r in subset]
        ax.vlines(x, b, u, color=color, alpha=0.6, lw=1)
        ax.scatter(x, b, color=color, s=22, label=f"{asp}, base")
        ax.scatter(
            x, u, facecolors="none", edgecolors=color, s=30, label=f"{asp}, twin"
        )
    lim = [
        min(ax.get_xlim()[0], ax.get_ylim()[0]),
        max(ax.get_xlim()[1], ax.get_ylim()[1]),
    ]
    ax.plot(lim, lim, color=".6", ls="--", lw=1, zorder=0)
    ax.set(
        xlim=lim,
        ylim=lim,
        aspect="equal",
        xlabel="Full-text effect (expected stars, B − A)",
        ylabel="Target-aspect transplant effect (expected stars)",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "paired-effects.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items")
    p.add_argument("twins")
    p.add_argument("out")
    p.add_argument("--votes")
    p.add_argument("--baselines")
    p.add_argument(
        "--tie-tol",
        type=float,
        default=1e-6,
        help="Numerical equality tolerance; fix thresholds on development data",
    )
    p.add_argument("--figure-run")
    p.add_argument("--figure-seed", type=int, default=0)
    p.add_argument("--figure-mix", type=float, default=1)
    p.add_argument("--figure-rotate", type=float, default=1)
    main(p.parse_args())
