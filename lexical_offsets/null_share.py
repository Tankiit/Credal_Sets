"""Non-edit nulls and a cancellation-safe kernel share.

Claim 1 ("probes miss a measurable part of what a lexical edit does") needs a
null: what does the kernel share look like for an offset that is *not* a
human edit?  We compare the observed edit share to

  * random directions with the same norm (geometry-only null),
  * random cross-review pairs, norm-matched to the edits (non-edit null),
  * human edits whose star rating did not change (`human_effect == 0`).

We report two shares:
  share_abs = |t_ker| / (|t_vis| + |t_ker|)      (current headline; bounded)
  share_sq  = t_ker^2 / (t_vis^2 + t_ker^2)      (cancellation-safe, bounded)
plus the norm share ||d_ker||^2 / ||d||^2.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from .common import RESULTS, bootstrap_ci, write_csv, write_json
from .embed import embed_split
from .experiments import aspect_indices, build_probes, decompose_offset, decompose_pair
from .pairs import load_cebab_pairs


def _shares(t_vis: float, t_ker: float, d: np.ndarray, d_ker: np.ndarray) -> dict:
    a = abs(t_vis) + abs(t_ker)
    q = t_vis ** 2 + t_ker ** 2
    return {
        "share_abs": abs(t_ker) / a if a > 1e-12 else float("nan"),
        "share_sq": t_ker ** 2 / q if q > 1e-12 else float("nan"),
        "share_norm": float(np.dot(d_ker, d_ker) / max(np.dot(d, d), 1e-12)),
        "t_vis": t_vis, "t_ker": t_ker,
    }


def _decompose(bundle, h0, h1, aspect):
    row = decompose_offset(h0, h1, bundle, aspect)
    if not row:
        return None
    d = np.asarray(h1, float) - np.asarray(h0, float)
    d_ker = d - d @ bundle.P.T
    out = {**row, **_shares(row["task_vis"], row["task_ker"], d, d_ker)}
    if aspect and "task_ker_aspect" in row:
        pos, neg = aspect_indices(bundle.names, aspect)
        W = bundle.concept.coef[[pos, neg]].astype(np.float64)
        gram = W @ W.T
        Pa = W.T @ np.linalg.pinv(gram + 1e-6 * max(1.0, float(np.trace(gram))) * np.eye(2),
                                  rcond=1e-10) @ W
        d_ker_a = d - d @ Pa.T
        a = _shares(row["task_vis_aspect"], row["task_ker_aspect"], d, d_ker_a)
        out.update({f"{k}_aspect": v for k, v in a.items()})
    return out


def run_null_share(n_random: int = 10, seed: int = 0) -> dict:
    bundle = build_probes("cebab")
    test = embed_split("cebab", "test")
    train = embed_split("cebab", "train")
    data = {"test": test, "train": train}
    pairs = load_cebab_pairs(["test"])
    rng = np.random.default_rng(seed)

    observed, random_null, noop_rows = [], [], []
    for p in pairs:
        h0 = test["h"][p.original_index].astype(np.float64)
        h1 = test["h"][p.edit_index].astype(np.float64)
        d = h1 - h0
        norm = float(np.linalg.norm(d))
        if norm < 1e-9:
            continue
        obs = _decompose(bundle, h0, h1, p.aspect)
        if obs is None:
            continue
        obs.update({"kind": p.typology, "aspect": p.aspect, "key": p.key})
        observed.append(obs)
        # geometry-only null: random direction, same norm
        for _ in range(n_random):
            r = rng.normal(size=d.shape)
            r /= max(np.linalg.norm(r), 1e-12)
            rnd = _decompose(bundle, h0, h0 + r * norm, p.aspect)
            if rnd is not None:
                random_null.append(rnd)

    # non-edit null: random cross-review pairs, norm-matched to the edits.
    originals = [(i, r) for i, r in enumerate(test["rows"])
                 if (r.get("info") or {}).get("is_original")]
    H = test["h"][[i for i, _ in originals]].astype(np.float64)
    cross = []
    for i in range(len(H)):
        for j in range(i + 1, len(H)):
            d = H[j] - H[i]
            n = float(np.linalg.norm(d))
            if n < 1e-9:
                continue
            cross.append((n, d))
    cross_norms = np.asarray([c[0] for c in cross])
    edit_norms = np.asarray([np.linalg.norm(test["h"][p.edit_index] - test["h"][p.original_index])
                             for p in pairs])
    cross_rows = []
    for p, target_norm in zip(pairs, edit_norms):
        lo, hi = 0.9 * target_norm, 1.1 * target_norm
        candidates = np.where((cross_norms >= lo) & (cross_norms <= hi))[0]
        if len(candidates) == 0:
            candidates = np.argsort(np.abs(cross_norms - target_norm))[:20]
        d = cross[int(rng.choice(candidates))][1]
        h0 = test["h"][p.original_index].astype(np.float64)
        row = _decompose(bundle, h0, h0 + d, p.aspect)
        if row is not None:
            row.update({"kind": p.typology, "aspect": p.aspect, "key": p.key})
            cross_rows.append(row)

    # human no-op edits (star rating unchanged), train + test
    noop_pairs = [p for p in load_cebab_pairs(["train", "test"]) if p.human_effect == 0]
    for p in noop_pairs:
        split = p.split
        row = _decompose(bundle,
                         data[split]["h"][p.original_index].astype(np.float64),
                         data[split]["h"][p.edit_index].astype(np.float64),
                         p.aspect)
        if row is not None:
            row.update({"kind": p.typology, "aspect": p.aspect, "key": p.key})
            noop_rows.append(row)

    def summarise(rows, label):
        out = {"label": label, "n": len(rows)}
        for metric in ["share_abs", "share_sq", "share_norm", "task_vis", "task_ker",
                       "share_abs_aspect", "share_sq_aspect", "share_norm_aspect"]:
            vals = [r[metric] for r in rows if np.isfinite(r[metric])]
            m, lo, hi = bootstrap_ci(vals)
            out[metric] = {"mean": m, "lo": lo, "hi": hi}
        return out

    observed_s = summarise(observed, "observed human edits")
    random_s = summarise(random_null, "random direction (same norm)")
    cross_s = summarise(cross_rows, "cross-review non-edit (norm-matched)")
    noop_s = summarise(noop_rows, "human edits with zero star change")

    # paired difference observed - null on share_abs / share_sq
    diffs = {}
    for metric in ["share_abs", "share_sq"]:
        obs_vals = [r[metric] for r in observed]
        rnd_vals = [r[metric] for r in random_null]
        cross_vals = [r[metric] for r in cross_rows]
        diffs[metric] = {
            "vs_random": list(bootstrap_ci(obs_vals)[1:]),
            "vs_cross": list(bootstrap_ci(obs_vals)[1:]),
        }

    summary = {
        "observed": observed_s, "random_direction": random_s,
        "cross_review": cross_s, "noop_human": noop_s,
        "by_typology": {},
    }
    by = defaultdict(list)
    for r in observed:
        by[r["kind"]].append(r)
    for kind, rows in by.items():
        summary["by_typology"][kind] = summarise(rows, kind)

    write_csv(RESULTS / "null_share_rows.csv",
              [{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
               for r in observed])
    write_json(RESULTS / "null_share_summary.json", summary)

    lines = ["# Non-edit null and cancellation-safe share", "",
             "Observed = 1,412 CEBaB test edits. Nulls: random directions with the same norm,",
             "norm-matched cross-review pairs, and human edits with zero star change.", "",
             "| sample | n | full share_abs | full share_sq | aspect share_abs | aspect share_sq |",
             "|---|---:|---:|---:|---:|---:|"]
    for s in [observed_s, random_s, cross_s, noop_s]:
        lines.append(f"| {s['label']} | {s['n']} | "
                     f"{s['share_abs']['mean']:.3f} [{s['share_abs']['lo']:.3f}, {s['share_abs']['hi']:.3f}] | "
                     f"{s['share_sq']['mean']:.3f} | "
                     f"{s['share_abs_aspect']['mean']:.3f} [{s['share_abs_aspect']['lo']:.3f}, {s['share_abs_aspect']['hi']:.3f}] | "
                     f"{s['share_sq_aspect']['mean']:.3f} |")
    lines += ["", "## Observed by edit type", "",
              "| type | n | share_abs | share_sq |", "|---|---:|---:|---:|"]
    for kind, s in summary["by_typology"].items():
        lines.append(f"| {kind} | {s['n']} | {s['share_abs']['mean']:.3f} | {s['share_sq']['mean']:.3f} |")
    (RESULTS / "null_share_summary.md").write_text("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    s = run_null_share()
    for k in ["observed", "random_direction", "cross_review", "noop_human"]:
        print(k, s[k]["share_abs"], s[k]["share_sq"])
