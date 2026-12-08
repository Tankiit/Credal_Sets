"""Agreement of DIFFVEC, the aspect margin, and the full classifier with
published adjective orderings.

The published rank lookup is the answer key: an item enters the comparison when
the frozen scale inventory covers both endpoints with a unique oriented sign
(rank_status "covered"). The rank method itself is excluded from the compared
methods — scoring it against the same scale would be perfect by construction.

diffvec and rank are per-item model-free scores; aspect_score and full are the
base model's readout/full-text quantities and are reported once per training
checkpoint (they repeat across twin seeds and mixes within a run). Rows carry
family=None for cohort-level counts and family=<name> for per-pair agreement
across the covered contexts of each adjective pair.
"""

import argparse
from collections import Counter, defaultdict

import numpy as np

from .items import read_jsonl, write_jsonl

METHODS_FROM_BASELINES = ("diffvec",)
METHODS_FROM_SWEEP = ("aspect_score", "full")
VERDICTS = {1: "agree", -1: "reverse", 0: "tie"}


def sign_of(score, tie_tol):
    return 0 if abs(score) <= tie_tol else int(np.sign(score))


def keyed(path, fingerprints):
    rows = read_jsonl(path)
    mapping = {r["item_id"]: r for r in rows}
    if (
        len(mapping) != len(rows)
        or {k: r["fingerprint"] for k, r in mapping.items()} != fingerprints
    ):
        raise ValueError(f"Item mismatch in {path}")
    return mapping


def collect_run_scores(sweep_rows, fingerprints):
    """run -> {item_id: row}, verifying fingerprints and within-run invariance."""
    sweep = defaultdict(dict)
    for r in sweep_rows:
        key = r["item_id"]
        config = (r["run"], r["mix"], r.get("twin_seed", 0))
        if r["fingerprint"] != fingerprints[key] or key in sweep[config]:
            raise ValueError("Invalid twin results")
        sweep[config][key] = r
    if not sweep:
        raise ValueError("Empty sweep")
    # full/aspect_score are base-model quantities: invariant across twin
    # configs (mix/seed) within a run, and allowed to differ across runs.
    by_run = defaultdict(list)
    for config, group in sweep.items():
        by_run[config[0]].append(group)
    run_scores = {}
    for run, groups in by_run.items():
        reference = groups[0]
        for group in groups[1:]:
            for key, row in group.items():
                for method in METHODS_FROM_SWEEP:
                    if abs(row[method] - reference[key][method]) > 1e-9:
                        raise ValueError(
                            f"{method} varies across twin configs of {run} at {key}"
                        )
        run_scores[run] = reference
    return run_scores


def verdict_counts(score_at, keys, tie_tol):
    counts = Counter()
    for key in keys:
        counts[VERDICTS[sign_of(score_at(key), tie_tol)]] += 1
    return counts


def main(args):
    items = read_jsonl(args.items)
    fingerprints = {r["item_id"]: r["fingerprint"] for r in items}
    baselines = keyed(args.baselines, fingerprints)
    run_scores = collect_run_scores(read_jsonl(args.sweep), fingerprints)
    runs = sorted(run_scores)

    covered = sorted(
        k
        for k, row in baselines.items()
        if row["rank_status"] == "covered" and row["rank"] is not None
    )
    family_of = {r["item_id"]: r.get("family") for r in items}
    family_sizes = Counter(f for f in family_of.values() if f)
    scopes = [("cohort", None, covered)]
    for family in sorted(family_sizes):
        keys = [k for k in covered if family_of[k] == family]
        if keys:
            scopes.append(("pair", family, keys))

    results = []
    for scope, family, keys in scopes:
        total = len(items) if family is None else family_sizes[family]
        for method in METHODS_FROM_BASELINES:
            c = verdict_counts(lambda k: baselines[k][method], keys, args.tie_tol)
            results.append(
                dict(scope=scope, method=method, run=None, family=family,
                     covered=len(keys), total=total, eligible=len(keys),
                     agree=c.get("agree", 0), reverse=c.get("reverse", 0),
                     tie=c.get("tie", 0))
            )
        for run in runs:
            for method in METHODS_FROM_SWEEP:
                c = verdict_counts(
                    lambda k, run=run, method=method: run_scores[run][k][method],
                    keys, args.tie_tol,
                )
                results.append(
                    dict(scope=scope, method=method, run=run, family=family,
                         covered=len(keys), total=total, eligible=len(keys),
                         agree=c.get("agree", 0), reverse=c.get("reverse", 0),
                         tie=c.get("tie", 0))
                )
    write_jsonl(args.out, results)
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items")
    p.add_argument("baselines")
    p.add_argument("sweep")
    p.add_argument("out")
    p.add_argument("--tie-tol", type=float, default=1e-6)
    return p.parse_args(argv)


if __name__ == "__main__":
    main(parse_args())
