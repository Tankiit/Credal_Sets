"""Build paper-ready tables from the experiment summaries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import RESULTS


def _fmt(d, digits=3):
    if d is None or not isinstance(d, dict) or "mean" not in d:
        return ""
    if not np.isfinite(d["mean"]):
        return ""
    if "lo" in d and np.isfinite(d.get("lo", np.nan)):
        return f"{d['mean']:.{digits}f} [{d['lo']:.{digits}f}, {d['hi']:.{digits}f}]"
    return f"{d['mean']:.{digits}f}"


def _save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    (RESULTS / f"{name}.md").write_text(df.to_markdown(index=False) + "\n")


def table_e1() -> None:
    s = json.loads((RESULTS / "e1_summary_cebab.json").read_text())
    rows = []
    for g in s["by_typology"]:
        rows.append({
            "edit type": g["group"],
            "n": g["n"],
            "human effect (stars)": _fmt(g["human_effect"], 2),
            "task effect (rating)": _fmt(g["task_delta_exact"], 2),
            "kernel share (8 concepts)": _fmt(g["task_kernel_frac"], 3),
            "kernel share (aspect only)": _fmt(g["task_kernel_frac_aspect"], 3),
            "Spearman(task, human)": f"{g['spearman_task_human']:.2f}",
        })
    rows.append({
        "edit type": "ALL",
        "n": s["n_pairs"],
        "human effect (stars)": _fmt(s["overall"]["human_effect"], 2),
        "task effect (rating)": _fmt(s["overall"]["task_delta_exact"], 2),
        "kernel share (8 concepts)": _fmt(s["overall"]["task_kernel_frac"], 3),
        "kernel share (aspect only)": _fmt(s["overall"]["task_kernel_frac_aspect"], 3),
        "Spearman(task, human)": f"{s['overall']['spearman_task_human']:.2f}",
    })
    _save(pd.DataFrame(rows), "table1_e1_cebab")


def table_e2() -> None:
    s = json.loads((RESULTS / "e2_summary.json").read_text())
    rm = {r["source"]: r for r in s.get("range_matched", [])}
    rows = []
    for p in s["pairs"]:
        if p.get("skipped"):
            continue
        r = rm.get(p["source"], {})
        rows.append({
            "source": p["source"], "target": p["target"], "kind": p["kind"], "n": p["n"],
            "mean probe Δ": f"{p['probe_delta_mean']:.2f}",
            "task SD": f"{p['task_sd']:.2f}",
            "kernel task SD": f"{p['task_ker_sd']:.2f}",
            "probe R²": f"{p['probe_r2']:.2f}",
        })
    _save(pd.DataFrame(rows), "table2_e2_pairs")
    rows = []
    for r in s.get("range_matched", []):
        rows.append({
            "source": r["source"], "n synonym": r["n_synonym"],
            "n matched antonym": r["n_matched_antonym"],
            "antonym probe mean": f"{r['antonym_probe_mean_matched']:.2f}",
            "synonym probe mean": f"{r['synonym_probe_mean']:.2f}",
            "antonym kernel SD": f"{r['antonym_ker_sd_matched']:.3f}",
            "synonym kernel SD": f"{r['synonym_ker_sd']:.3f}",
            "ratio": f"{r['ker_sd_ratio_matched']:.2f}",
        })
    _save(pd.DataFrame(rows), "table2b_e2_matched")


def table_e3() -> None:
    s = json.loads((RESULTS / "e3_summary.json").read_text())
    df = pd.read_csv(RESULTS / "e3_triples_templates.csv")
    rows = []
    for cond, sub in [("all", df), ("matched (|Δ probe| ≤ 0.5)", df[df["matched_probe_gap"] <= 0.5])]:
        for direction, label in [("pos_to_neg", "positive → negative"),
                                 ("neg_to_pos", "negative → positive")]:
            g = sub[sub["direction"] == direction]
            if len(g) == 0:
                continue
            rows.append({
                "condition": cond, "direction": label, "n": len(g),
                "negation Δ probe": f"{g['delta_s_neg'].mean():.2f}",
                "antonym Δ probe": f"{g['delta_s_ant'].mean():.2f}",
                "negation task Δ": f"{g['task_delta_neg'].mean():.2f}",
                "antonym task Δ": f"{g['task_delta_ant'].mean():.2f}",
                "cos(kernel_neg, kernel_ant)": f"{g['cos_ker'].mean():.3f}",
            })
    _save(pd.DataFrame(rows), "table3_e3_templates")


def table_e5() -> None:
    s = json.loads((RESULTS / "e5_summary_cebab.json").read_text())
    rows = [{"probe": "full (8 concepts)", "n": s["full"]["n"],
             "kernel share": _fmt(s["full"], 3)},
            {"probe": "aspect only (2 concepts)", "n": s["aspect_only"]["n"],
             "kernel share": _fmt(s["aspect_only"], 3)},
            {"probe": "random 6 (control)", "n": s["random_subset"]["k=6"]["n"],
             "kernel share": _fmt(s["random_subset"]["k=6"], 3)}]
    for a, d in s["leave_aspect_out"].items():
        rows.append({"probe": f"leave {a} out (6 concepts)", "n": d["n"],
                     "kernel share": _fmt(d, 3)})
    _save(pd.DataFrame(rows), "table4_e5_withheld")


def table_e6() -> None:
    s = json.loads((RESULTS / "e6_summary.json").read_text())
    rows = [
        {"dataset": "CEBaB (test)", "n": s["cebab"]["n"],
         "kernel share": _fmt(s["cebab"]["kernel_frac"], 3),
         "aspect kernel share": _fmt(s["cebab"]["kernel_frac_aspect"], 3),
         "concept probe": "AUC 0.919", "task probe": "Spearman 0.886"},
        {"dataset": "CAD-IMDb", "n": s["imdb_cad"]["n"],
         "kernel share": _fmt(s["imdb_cad"]["kernel_frac"], 3),
         "aspect kernel share": "",
         "concept probe": "AUC 0.848 (IMDB-C)",
         "task probe": f"AUC {s['imdb_cad']['transfer']['task_probe_auc_on_cad']:.3f} on CAD"},
    ]
    _save(pd.DataFrame(rows), "table5_e6_replication")


def table_misc() -> None:
    e4 = json.loads((RESULTS / "e4_summary.json").read_text())
    e7 = json.loads((RESULTS / "e7_summary.json").read_text())
    e8 = json.loads((RESULTS / "e8_summary.json").read_text())
    rows = []
    for k in ["rho_probe_score", "rho_task_score", "rho_offset_norm", "rho_ker_norm"]:
        rows.append({"analysis": f"E4 median |rho| {k}",
                     "value": f"{np.median(np.abs([r[k] for r in e4['per_ladder']])):.2f}"})
    rows.append({"analysis": "E7 span vs sentence cosine",
                 "value": _fmt(e7["cos_span_sent"], 3)})
    rows.append({"analysis": "E7 fraction cosine > 0.5",
                 "value": f"{e7['frac_cos_above_0.5']:.2f}"})
    rows.append({"analysis": "E7 span / sentence norm",
                 "value": _fmt(e7["norm_ratio"], 2)})
    for kind in ["antonym", "synonym"]:
        d = e8[kind]
        rows.append({"analysis": f"E8 {kind}: static MAE", "value": f"{d['mae_static']['mean']:.3f}"})
        rows.append({"analysis": f"E8 {kind}: contextual MAE", "value": f"{d['mae_ctx']['mean']:.3f}"})
        rows.append({"analysis": f"E8 {kind}: within-pair R²", "value": f"{d['within_r2_ctx']['mean']:.3f}"})
        rows.append({"analysis": f"E8 {kind}: residual SD", "value": f"{d['within_sd_resid']['mean']:.3f}"})
    _save(pd.DataFrame(rows), "table6_misc")


def make_all() -> None:
    table_e1()
    table_e2()
    table_e3()
    table_e5()
    table_e6()
    table_misc()
    print(f"wrote tables to {RESULTS}")


if __name__ == "__main__":
    make_all()
