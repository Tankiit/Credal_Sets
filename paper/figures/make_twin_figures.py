"""Regenerate the two twin figures from the shipped result files.

Figure 2 (intervention agreement vs mixing strength) reads results/summary.csv.
Figure 3 (reference vs twin human-rating agreement) reads the nine
results/twin_human_s*_t*.summary.json files.

Usage:
    python paper/figures/make_twin_figures.py
"""
from pathlib import Path
import csv
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures" / "twins"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = ["cebab", "civil_comments", "goemotions", "imdb_cad"]
LABELS = {"cebab": "CEBaB", "civil_comments": "Civil Comments",
          "goemotions": "GoEmotions", "imdb_cad": "IMDB-CAD"}
MIXES = [0.0, 0.5, 1.0, 2.0]


def figure_agreement() -> None:
    rows = list(csv.DictReader((ROOT / "results" / "summary.csv").open()))
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for ds in DATASETS:
        ys = [float(next(r["intervened_agree_mean"] for r in rows
                         if r["dataset"] == ds and r["head_input"] == "logits"
                         and float(r["mix"]) == m)) for m in MIXES]
        ax.plot(MIXES, ys, marker="o", label=LABELS[ds])
    ax.plot(MIXES, [1.0] * 4, linestyle="--", color="0.5", label="CEM (all datasets)")
    ax.set_xlabel("mixing strength")
    ax.set_ylabel("intervention agreement")
    ax.set_ylim(0.5, 1.02)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_intervention_agreement.png", dpi=300)
    fig.savefig(OUT / "fig1_intervention_agreement.pdf")
    plt.close(fig)


def figure_faithfulness() -> None:
    models: dict[str, dict] = {}
    for path in sorted(glob.glob(str(ROOT / "results" / "twin_human_s*_t*.summary.json"))):
        data = json.loads(Path(path).read_text())
        seed = Path(path).name.split("_s")[1][0]
        models.setdefault(seed, {"model": data["model_human_spearman"], "twins": []})
        models[seed]["twins"].append(data["twin_human_spearman"])
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    for i, (seed, data) in enumerate(sorted(models.items())):
        ax.scatter([i - 0.12] * len(data["twins"]), data["twins"], s=22, color="0.45", zorder=3)
        ax.scatter([i + 0.12], [data["model"]], s=60, marker="D", color="#3F5BD8", zorder=4)
    ax.axhline(0, color="0.8", linewidth=0.8, zorder=1)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"model seed {s}" for s in sorted(models)])
    ax.set_ylabel("Spearman with human effect")
    ax.set_ylim(-0.15, 0.55)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_human_faithfulness.png", dpi=300)
    fig.savefig(OUT / "fig2_human_faithfulness.pdf")
    plt.close(fig)


if __name__ == "__main__":
    figure_agreement()
    figure_faithfulness()
    print("wrote", OUT / "fig1_intervention_agreement.{png,pdf}")
    print("wrote", OUT / "fig2_human_faithfulness.{png,pdf}")
