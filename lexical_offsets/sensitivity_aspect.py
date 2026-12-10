"""Aspect-probe variant of the E1 sensitivity grid.

The shipped grid (``lexical_offsets.sensitivity``) records the full 8-concept
kernel share. The paper also reports the aspect-probe share, which is the
instrument for the lexical claims. This script runs the same 30-cell grid with
both shares recorded and writes ``results/lexical/e1_probe_sensitivity_aspect.csv``.

Usage:
    python -m lexical_offsets.sensitivity_aspect
"""
from __future__ import annotations

import json

import numpy as np

from .common import RESULTS, safe_spearman, write_csv
from .embed import embed_split
from .experiments import ProbeBundle, decompose_pair
from .pairs import load_cebab_pairs
from .probes import fit_concept_probe, fit_rating_probe, fit_task_probe


def run_aspect_sensitivity() -> dict:
    tr = embed_split("cebab", "train")
    te = embed_split("cebab", "test")
    meta = json.loads((RESULTS.parent.parent / "data" / "cebab" / "meta.json").read_text())
    names = meta["concept_names"]
    originals = np.asarray([bool((r.get("info") or {}).get("is_original")) for r in tr["rows"]])
    test_originals = np.asarray([bool((r.get("info") or {}).get("is_original")) for r in te["rows"]])
    pairs = load_cebab_pairs(["test"])
    data = {"test": te}
    task = fit_task_probe(tr["h"][originals], tr["y"][originals], 5)

    rows = []
    for train_label, mask in [("originals", originals),
                              ("all_train_rows", np.ones(len(tr["h"]), dtype=bool))]:
        for c_reg in [0.1, 0.3, 1.0, 3.0, 10.0]:
            concept = fit_concept_probe(tr["h"][mask], tr["C"][mask], names, C_reg=c_reg)
            for alpha in [0.1, 1.0, 10.0]:
                rating = fit_rating_probe(tr["h"][mask], tr["y"][mask], alpha=alpha)
                bundle = ProbeBundle("cebab", concept, task, rating,
                                     concept.projection_matrix(), names, int(mask.sum()), {})
                full, aspect = [], []
                for pair in pairs:
                    row = decompose_pair(pair, data, bundle)
                    if not row:
                        continue
                    if np.isfinite(row["task_kernel_frac"]):
                        full.append(row["task_kernel_frac"])
                    if np.isfinite(row["task_kernel_frac_aspect"]):
                        aspect.append(row["task_kernel_frac_aspect"])
                rows.append({
                    "concept_train": train_label, "concept_C": c_reg,
                    "rating_alpha": alpha, "n": len(full),
                    "kernel_share": float(np.mean(full)) if full else float("nan"),
                    "aspect_kernel_share": float(np.mean(aspect)) if aspect else float("nan"),
                    "concept_auc_test_originals": float(
                        concept.auc(te["h"][test_originals], te["C"][test_originals])["mean_auc"]),
                    "task_spearman_test_originals": safe_spearman(
                        rating.predict(te["h"][test_originals]), te["y"][test_originals]),
                })
    write_csv(RESULTS / "e1_probe_sensitivity_aspect.csv", rows)
    primary = next(r for r in rows if r["concept_train"] == "originals"
                   and r["concept_C"] == 1.0 and r["rating_alpha"] == 1.0)
    values = [r["aspect_kernel_share"] for r in rows if np.isfinite(r["aspect_kernel_share"])]
    summary = {
        "n_cells": len(rows),
        "primary_aspect": primary["aspect_kernel_share"],
        "primary_full": primary["kernel_share"],
        "aspect_min": min(values), "aspect_max": max(values),
        "full_min": min(r["kernel_share"] for r in rows),
        "full_max": max(r["kernel_share"] for r in rows),
    }
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    run_aspect_sensitivity()
