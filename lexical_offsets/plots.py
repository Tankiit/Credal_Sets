"""Figures for the lexical-offset experiments."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import FIGURES, RESULTS


def _save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _load_json(name):
    return json.loads((RESULTS / name).read_text())


def fig1_context_transplant() -> None:
    summary = _load_json("e2_summary.json")
    df = pd.read_csv(RESULTS / "e2_contexts_cebab.csv")
    paired = pd.DataFrame(summary["paired"])

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.0], hspace=0.42, wspace=0.38)

    # (A) PCA of the kernel offset for one substitution.
    ax = fig.add_subplot(gs[0, 0])
    vec = np.load(RESULTS / "e2_vectors" / "good_to_bad.npz", allow_pickle=True)
    X = np.asarray(vec["d_ker"], dtype=float)
    y = np.asarray(vec["task_delta"], dtype=float)
    Xc = X - X.mean(0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt[:2].T
    lim = np.percentile(np.abs(y), 98)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="coolwarm", vmin=-lim, vmax=lim,
                    s=26, alpha=0.85, edgecolors="none")
    ax.set_xlabel("kernel PC 1")
    ax.set_ylabel("kernel PC 2")
    ax.set_title("A. good → bad: kernel offsets across 160 carriers", loc="left", fontsize=11)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("task effect (rating points)", fontsize=9)
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    ax.axvline(0, color="grey", lw=0.5, ls=":")

    # (B) probe-visible change vs task effect.
    ax = fig.add_subplot(gs[0, 1])
    for pair, color, label in [("good->bad", "#c0392b", "good → bad (antonym)"),
                               ("good->great", "#2980b9", "good → great (near-synonym)")]:
        d = df[df["pair"] == pair]
        ax.scatter(d["probe_delta_norm"], d["task_delta_exact"], s=18, alpha=0.55,
                   color=color, label=label, edgecolors="none")
        # binned mean +/- sd
        q = pd.qcut(d["probe_delta_norm"], 7, duplicates="drop")
        g = d.groupby(q, observed=True).agg(x=("probe_delta_norm", "mean"),
                                            y=("task_delta_exact", "mean"),
                                            sd=("task_delta_exact", "std"))
        ax.errorbar(g["x"], g["y"], yerr=g["sd"], color=color, lw=1.6, capsize=2,
                    marker="o", ms=4)
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("probe-visible offset (‖Δ concept logits‖)")
    ax.set_ylabel("task effect (rating points)")
    ax.set_title("B. same probe-visible change, different task effect", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)

    # (C) kernel SD scales with the size of the probe-visible change.
    ax = fig.add_subplot(gs[1, 0])
    pr = pd.DataFrame([p for p in summary["pairs"] if not p.get("skipped")])
    for kind, color, label in [("antonym", "#c0392b", "antonym"),
                               ("synonym", "#2980b9", "near-synonym")]:
        d = pr[pr["kind"] == kind]
        ax.scatter(d["probe_delta_mean"], d["task_ker_sd"], s=40, color=color,
                   label=label, alpha=0.85, edgecolors="white", linewidth=0.4)
    if len(pr) > 2:
        b = np.polyfit(pr["probe_delta_mean"], pr["task_ker_sd"], 1)
        xs = np.linspace(pr["probe_delta_mean"].min(), pr["probe_delta_mean"].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="grey", lw=1.2, ls="--")
        rho = pr[["probe_delta_mean", "task_ker_sd"]].corr(method="spearman").iloc[0, 1]
        ax.text(0.03, 0.95, f"Spearman = {rho:.2f}", transform=ax.transAxes,
                fontsize=8, va="top")
    ax.set_xlabel("mean probe-visible change of the substitution")
    ax.set_ylabel("SD of kernel task effect")
    ax.set_title("C. kernel effect scales with the edit", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)

    # (D) probe-range matched control.
    ax = fig.add_subplot(gs[1, 1])
    rm = pd.DataFrame(summary.get("range_matched", []))
    if len(rm):
        rm = rm.sort_values("ker_sd_ratio_matched")
        xs = np.arange(len(rm))
        ax.plot(xs, rm["antonym_ker_sd_matched"], "o-", color="#c0392b",
                label="antonym (matched range)")
        ax.plot(xs, rm["synonym_ker_sd"], "o-", color="#2980b9", label="near-synonym")
        for x, a, b in zip(xs, rm["antonym_ker_sd_matched"], rm["synonym_ker_sd"]):
            ax.plot([x, x], [a, b], color="grey", lw=0.7, alpha=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(rm["source"], rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("SD of kernel task effect")
        ax.set_title("D. matched on probe-visible change", loc="left", fontsize=11)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.text(0.03, 0.04, f"median ratio = {rm['ker_sd_ratio_matched'].median():.2f}",
                transform=ax.transAxes, fontsize=8, va="bottom")
    else:
        ax.axis("off")

    # (E) distribution of the task effect for the same substitution.
    ax = fig.add_subplot(gs[1, 2])
    for pair, color, label in [("good->bad", "#c0392b", "good → bad"),
                               ("good->great", "#2980b9", "good → great")]:
        d = df[df["pair"] == pair]
        ax.hist(d["task_delta_exact"], bins=24, density=True, alpha=0.45, color=color,
                label=label, edgecolor="white", linewidth=0.4)
        ax.axvline(d["task_delta_exact"].mean(), color=color, lw=1.5, ls="--")
    ax.set_xlabel("task effect (rating points)")
    ax.set_ylabel("density")
    ax.set_title("E. same substitution, different task effects", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Figure 1. The probe-invisible part of a lexical edit is context-dependent, "
                 "but it scales with the edit and is not specific to antonyms",
                 fontsize=12, y=1.01)
    _save(fig, "fig1_context_transplant")


def fig2_edit_typology() -> None:
    rows = pd.read_csv(RESULTS / "e1_pairs_cebab.csv")
    summary = _load_json("e1_summary_cebab.json")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.0))
    ax = axes[0, 0]
    groups = summary["by_typology"]
    names = [g["group"] for g in groups]
    vals = [g["task_kernel_frac"]["mean"] for g in groups]
    los = [g["task_kernel_frac"]["mean"] - g["task_kernel_frac"]["lo"] for g in groups]
    his = [g["task_kernel_frac"]["hi"] - g["task_kernel_frac"]["mean"] for g in groups]
    ax.barh(names, vals, xerr=[los, his], color="#c0392b", alpha=0.85, capsize=2)
    ax.set_xlabel("share of task effect in ker(C), full 8-concept probe")
    ax.set_xlim(0, 0.6)
    ax.set_title("A. Probe-invisible share by edit type", loc="left", fontsize=11)

    ax = axes[0, 1]
    vals = [g["task_kernel_frac_aspect"]["mean"] for g in groups]
    los = [g["task_kernel_frac_aspect"]["mean"] - g["task_kernel_frac_aspect"]["lo"] for g in groups]
    his = [g["task_kernel_frac_aspect"]["hi"] - g["task_kernel_frac_aspect"]["mean"] for g in groups]
    ax.barh(names, vals, xerr=[los, his], color="#8e44ad", alpha=0.85, capsize=2)
    ax.set_xlabel("share of task effect in ker(C), aspect-only probe")
    ax.set_xlim(0, 0.75)
    ax.set_title("B. Same, with only the edited aspect supervised", loc="left", fontsize=11)

    ax = axes[1, 0]
    aspects = summary["by_aspect"]
    names = [a["group"] for a in aspects]
    vals = [a["task_kernel_frac"]["mean"] for a in aspects]
    los = [a["task_kernel_frac"]["mean"] - a["task_kernel_frac"]["lo"] for a in aspects]
    his = [a["task_kernel_frac"]["hi"] - a["task_kernel_frac"]["mean"] for a in aspects]
    ax.bar(names, vals, yerr=[los, his], color="#16a085", alpha=0.9, capsize=2)
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("task kernel fraction")
    ax.set_title("C. Consistent across aspects", loc="left", fontsize=11)

    ax = axes[1, 1]
    d = rows[np.isfinite(rows["human_effect"])]
    rng = np.random.default_rng(0)
    ax.scatter(d["human_effect"] + rng.normal(0, 0.08, len(d)), d["task_delta_exact"],
               s=12, alpha=0.30, color="#2c3e50", edgecolors="none")
    ax.axhline(0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("human edit effect (stars)")
    ax.set_ylabel("task effect (rating points)")
    ax.set_title("D. Human and probe-task effects agree", loc="left", fontsize=11)
    ax.text(0.02, 0.98, f"Spearman = {summary['overall']['spearman_task_human']:.2f}",
            transform=ax.transAxes, va="top", fontsize=9)

    fig.suptitle("Figure 2. The probe-invisible share depends on the kind of lexical edit",
                 fontsize=12, y=1.01)
    fig.tight_layout()
    _save(fig, "fig2_edit_typology")


def fig3_withheld_probe() -> None:
    s = _load_json("e5_summary_cebab.json")
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    labels = ["full\n(8 concepts)", "aspect only\n(2 concepts)", "random 6\n(control)"]
    vals = [s["full"]["mean"], s["aspect_only"]["mean"], s["random_subset"]["k=6"]["mean"]]
    los = [s["full"]["mean"] - s["full"]["lo"], s["aspect_only"]["mean"] - s["aspect_only"]["lo"],
           s["random_subset"]["k=6"]["mean"] - s["random_subset"]["k=6"]["lo"]]
    his = [s["full"]["hi"] - s["full"]["mean"], s["aspect_only"]["hi"] - s["aspect_only"]["mean"],
           s["random_subset"]["k=6"]["hi"] - s["random_subset"]["k=6"]["mean"]]
    for a in ["food", "service", "ambiance", "noise"]:
        labels.append(f"leave {a} out\n(6 concepts)")
        vals.append(s["leave_aspect_out"][a]["mean"])
        los.append(s["leave_aspect_out"][a]["mean"] - s["leave_aspect_out"][a]["lo"])
        his.append(s["leave_aspect_out"][a]["hi"] - s["leave_aspect_out"][a]["mean"])
    colors = ["#c0392b", "#8e44ad", "#95a5a6"] + ["#e67e22"] * 4
    ax.bar(range(len(vals)), vals, yerr=[los, his], color=colors, capsize=2, alpha=0.9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("task effect in ker(C)")
    ax.set_title("Figure 3. What concept supervision cannot see, and what withholding a concept adds",
                 loc="left", fontsize=11)
    fig.tight_layout()
    _save(fig, "fig3_withheld_probe")


def fig4_negation_antonym() -> None:
    s = _load_json("e3_summary.json")
    rows = pd.read_csv(RESULTS / "e3_triples_templates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    for direction, color in [("pos_to_neg", "#c0392b"), ("neg_to_pos", "#2980b9")]:
        d = rows[rows["direction"] == direction]
        ax.scatter(d["delta_s_neg"], d["delta_s_ant"], s=22, alpha=0.7, color=color,
                   label=("positive → negative" if direction == "pos_to_neg"
                          else "negative → positive"), edgecolors="none")
    lim = [min(rows["delta_s_neg"].min(), rows["delta_s_ant"].min()),
           max(rows["delta_s_neg"].max(), rows["delta_s_ant"].max())]
    ax.plot(lim, lim, color="grey", lw=0.8, ls="--", label="equal probe change")
    ax.set_xlabel("negation: Δ aspect probe score")
    ax.set_ylabel("antonym: Δ aspect probe score")
    ax.set_title("A. Negation is asymmetric", loc="left", fontsize=11)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    pw = s["templates_pairwise"]
    combos = ["neg-neg", "ant-ant", "neg-ant"]
    vals = [pw[c]["mean_cos_ker"] for c in combos]
    los = [pw[c]["mean_cos_ker"] - pw[c]["cos_ker_ci"][0] for c in combos]
    his = [pw[c]["cos_ker_ci"][1] - pw[c]["mean_cos_ker"] for c in combos]
    ax.bar(combos, vals, yerr=[los, his], color=["#2980b9", "#c0392b", "#8e44ad"],
           capsize=3, alpha=0.9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("cosine of kernel offsets")
    ax.set_title("B. Matched probe score: routes are similar", loc="left", fontsize=11)
    fig.suptitle("Figure 4. Negation vs antonym: route dependence is real but smaller than context dependence",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, "fig4_negation_antonym")


def fig5_probe_sensitivity() -> None:
    df = pd.read_csv(RESULTS / "e1_probe_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), sharey=True)
    for ax, train in zip(axes, ["originals", "all_train_rows"]):
        d = df[df["concept_train"] == train]
        pivot = d.pivot_table(index="rating_alpha", columns="concept_C",
                              values="kernel_share")
        im = ax.imshow(pivot.values, aspect="auto", cmap="magma", vmin=0.15, vmax=0.75)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels([str(a) for a in pivot.index])
        ax.set_xlabel("concept regularization C")
        ax.set_title(f"concept probe trained on {train.replace('_', ' ')}", fontsize=10)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                v = pivot.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.45 else "black", fontsize=8)
    axes[0].set_ylabel("task ridge alpha")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="kernel share")
    fig.suptitle("Figure 5. The absolute kernel share is probe-relative (30-cell grid)",
                 fontsize=11, y=1.03)
    _save(fig, "fig5_probe_sensitivity")


def fig6_null_share() -> None:
    s = _load_json("null_share_summary.json")
    labels = ["observed\nedits", "random\ndirection", "cross-review\nnon-edit", "human\nno-op"]
    keys = ["observed", "random_direction", "cross_review", "noop_human"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), sharey=True)
    for ax, suffix, title in [(axes[0], "share_abs", "full 8-concept probe"),
                              (axes[1], "share_abs_aspect", "aspect probe")]:
        vals = [s[k][suffix]["mean"] for k in keys]
        los = [s[k][suffix]["mean"] - s[k][suffix]["lo"] for k in keys]
        his = [s[k][suffix]["hi"] - s[k][suffix]["mean"] for k in keys]
        colors = ["#c0392b", "#95a5a6", "#7f8c8d", "#2980b9"]
        ax.bar(range(len(vals)), vals, yerr=[los, his], color=colors, capsize=3, alpha=0.9)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 0.85)
        ax.set_title(title, fontsize=10)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    axes[0].set_ylabel("kernel share")
    fig.suptitle("Figure 6. The observed kernel share is lower than random/no-op nulls, "
                 "but similar to a norm-matched cross-review baseline", fontsize=11, y=1.02)
    fig.tight_layout()
    _save(fig, "fig6_null_share")


def make_all() -> None:
    fig1_context_transplant()
    fig2_edit_typology()
    fig3_withheld_probe()
    fig4_negation_antonym()
    fig5_probe_sensitivity()
    fig6_null_share()


if __name__ == "__main__":
    make_all()
    print(f"wrote figures to {FIGURES}")
