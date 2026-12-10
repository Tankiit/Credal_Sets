"""Probe/task sensitivity grid for the kernel share (E1b)."""

from __future__ import annotations

import json

import numpy as np

from .common import RESULTS, safe_spearman, write_csv, write_json
from .embed import embed_split
from .experiments import ProbeBundle, decompose_pair
from .pairs import load_cebab_pairs
from .probes import fit_concept_probe, fit_rating_probe, fit_task_probe


def run_e1_sensitivity() -> dict:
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
                vals = []
                for p in pairs:
                    row = decompose_pair(p, data, bundle)
                    if row and np.isfinite(row["task_kernel_frac"]):
                        vals.append(row["task_kernel_frac"])
                rows.append({
                    "concept_train": train_label, "concept_C": c_reg,
                    "rating_alpha": alpha, "n": len(vals),
                    "kernel_share": float(np.mean(vals)),
                    "concept_auc_test_originals": float(
                        concept.auc(te["h"][test_originals], te["C"][test_originals])["mean_auc"]),
                    "task_spearman_test_originals": safe_spearman(
                        rating.predict(te["h"][test_originals]), te["y"][test_originals]),
                })
    write_csv(RESULTS / "e1_probe_sensitivity.csv", rows)
    summary = {
        "n_cells": len(rows),
        "primary": next(r["kernel_share"] for r in rows
                        if r["concept_train"] == "originals" and r["concept_C"] == 1.0
                        and r["rating_alpha"] == 1.0),
        "min": min(r["kernel_share"] for r in rows),
        "max": max(r["kernel_share"] for r in rows),
        "rows": rows,
    }
    write_json(RESULTS / "e1_probe_sensitivity.json", summary)
    return summary


if __name__ == "__main__":
    print(run_e1_sensitivity())
