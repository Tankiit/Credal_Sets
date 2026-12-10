"""E9: do lexical-semantic context features explain kernel variance?

The model is deliberately within-substitution: each substitution is fitted
separately (equivalent to a saturated substitution fixed effect), so a feature
cannot win by proxying for *which* word was changed.  We compare out-of-fold R²
for length-only, length + probe magnitude, and length + probe magnitude +
lexical features, for kernel / visible / total / |kernel| targets.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import RESULTS, write_csv, write_json
from .context_features import extract

TARGETS = {
    "kernel_aspect": "task_ker_aspect",
    "visible_aspect": "task_vis_aspect",
    "total": "task_delta_exact",
    "abs_kernel_aspect": "abs_task_ker_aspect",
}
LEXICAL_MAIN = ["in_negation_scope", "under_contrast", "irrealis_modal",
                "intensifier_nearby", "neg_x_pos", "contrast_x_pos",
                "irrealis_x_pos", "intens_x_pos"]
BASE = ["inv_length", "probe_delta_aspect"]


def build_features() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "e2_contexts_cebab.csv")
    df["abs_task_ker_aspect"] = df["task_ker_aspect"].abs()
    df = df.dropna(subset=["task_ker_aspect", "task_vis_aspect",
                           "task_delta_exact", "abs_task_ker_aspect"]).copy()
    feats = []
    for _, row in df.iterrows():
        f = extract(row["context_text"], row["source"])
        if not f:
            f = {"n_tokens": 1, "inv_length": 1.0, "log_length": 0.0,
                 "in_negation_scope": 0, "under_contrast": 0, "contrast_before": 0,
                 "irrealis_modal": 0, "modal_nearby": 0, "conditional": 0,
                 "intensifier_nearby": 0, "head_noun": "", "head_noun_group": "other",
                 "head_noun_specific": "other", "source_pos": 0,
                 "neg_x_pos": 0, "contrast_x_pos": 0, "irrealis_x_pos": 0,
                 "intens_x_pos": 0}
        f.update({"pair": row["pair"], "source": row["source"], "target": row["target"],
                  "kind": row["kind"], "context_index": row["context_index"],
                  "context_aspect": row["context_aspect"]})
        feats.append(f)
    fdf = pd.DataFrame(feats)
    out = df.merge(fdf, on=["pair", "source", "target", "kind", "context_index"],
                   how="left", suffixes=("", "_feat"))
    out.to_csv(RESULTS / "e9_context_features.csv", index=False)
    return out


def _head_columns(df: pd.DataFrame, max_heads: int = 8, min_count: int = 20) -> list[str]:
    counts = df["head_noun_specific"].value_counts()
    heads = [h for h, n in counts.items()
             if h != "other" and n >= min_count][:max_heads]
    return [f"head_{h}" for h in heads]


def _design(df: pd.DataFrame, numeric: list[str], head_cols: list[str],
            aspect_cols: list[str]) -> pd.DataFrame:
    X = df[numeric].astype(float).copy()
    for c in head_cols:
        noun = c[len("head_"):]
        X[c] = (df["head_noun_specific"] == noun).astype(float)
    for c in aspect_cols:
        aspect = c[len("aspect_"):]
        X[c] = (df["context_aspect"] == aspect).astype(float)
    return X


def _aspect_columns(df: pd.DataFrame) -> list[str]:
    vals = sorted(a for a in df["context_aspect"].dropna().unique() if a)
    return [f"aspect_{a}" for a in vals]


def _cv_r2(df: pd.DataFrame, target: str, X: pd.DataFrame, n_splits: int = 5) -> float:
    n = len(df)
    n_splits = max(2, min(n_splits, n // 4))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    pred = np.full(n, np.nan)
    for tr, te in kf.split(X):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X.iloc[tr], df[target].iloc[tr])
        pred[te] = model.predict(X.iloc[te])
    if not np.isfinite(pred).all():
        return float("nan")
    return float(r2_score(df[target], pred))


def _weighted(values, weights):
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    mask = np.isfinite(values)
    return (float(np.sum(values[mask] * weights[mask]) / np.sum(weights[mask]))
            if mask.sum() else float("nan"))


def _boot_ci(pair_df: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = pair_df[[col, "n"]].to_numpy(float)
    vals = vals[np.isfinite(vals[:, 0])]
    if len(vals) == 0:
        return [float("nan")] * 2
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        boots.append(np.average(vals[idx, 0], weights=vals[idx, 1]))
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def within_pair_models(df: pd.DataFrame, head_cols: list[str],
                       aspect_cols: list[str]) -> pd.DataFrame:
    rows = []
    for pair, g in df.groupby("pair"):
        if len(g) < 15:
            continue
        X_len = _design(g, ["inv_length"], [], [])
        X_lp = _design(g, BASE, [], [])
        X_lex = _design(g, ["inv_length"] + LEXICAL_MAIN, head_cols, [])
        X_lex_aspect = _design(g, ["inv_length"] + LEXICAL_MAIN, head_cols, aspect_cols)
        X_all = _design(g, BASE + LEXICAL_MAIN, head_cols, [])
        X_all_aspect = _design(g, BASE + LEXICAL_MAIN, head_cols, aspect_cols)
        X_len_aspect = _design(g, ["inv_length"], [], aspect_cols)
        row = {"pair": pair, "kind": g["kind"].iloc[0], "n": len(g)}
        for name, col in TARGETS.items():
            row[f"r2_{name}_len"] = _cv_r2(g, col, X_len)
            row[f"r2_{name}_lp"] = _cv_r2(g, col, X_lp)
            row[f"r2_{name}_lex_only"] = _cv_r2(g, col, X_lex)
            row[f"r2_{name}_lex_aspect"] = _cv_r2(g, col, X_lex_aspect)
            row[f"r2_{name}_all"] = _cv_r2(g, col, X_all)
            row[f"r2_{name}_all_aspect"] = _cv_r2(g, col, X_all_aspect)
            row[f"r2_{name}_len_aspect"] = _cv_r2(g, col, X_len_aspect)
            row[f"delta_{name}_all"] = row[f"r2_{name}_all"] - row[f"r2_{name}_lp"]
            row[f"delta_{name}_lex_only"] = row[f"r2_{name}_lex_only"] - row[f"r2_{name}_len"]
            row[f"delta_{name}_lex_aspect"] = (row[f"r2_{name}_lex_aspect"]
                                              - row[f"r2_{name}_len_aspect"])
            row[f"delta_{name}_all_len"] = row[f"r2_{name}_all"] - row[f"r2_{name}_len"]
            row[f"delta_{name}_all_aspect"] = (row[f"r2_{name}_all_aspect"]
                                              - row[f"r2_{name}_len_aspect"])
            for f in LEXICAL_MAIN:
                X_u = _design(g, BASE + [f], [], [])
                r_u = _cv_r2(g, col, X_u)
                row[f"r2_{name}_uni_{f}"] = r_u
                row[f"delta_{name}_uni_{f}"] = r_u - row[f"r2_{name}_lp"]
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_importance(df: pd.DataFrame, head_cols: list[str]) -> pd.DataFrame:
    X = _design(df, BASE + LEXICAL_MAIN, head_cols, [])
    pair_dummies = pd.get_dummies(df["pair"], drop_first=True, dtype=float)
    Xf = pd.concat([X, pair_dummies], axis=1)
    y = df["task_ker"].astype(float)
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xf, y)
    full = r2_score(y, model.predict(Xf))
    rows = []
    for c in X.columns:
        Xd = Xf.drop(columns=[c])
        md = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xd, y)
        rows.append({"feature": c, "drop_one_delta_r2": full - r2_score(y, md.predict(Xd))})
    return pd.DataFrame(rows).sort_values("drop_one_delta_r2", ascending=False)


def run_e9() -> dict:
    df = build_features()
    head_cols = _head_columns(df)
    aspect_cols = _aspect_columns(df)
    pair_df = within_pair_models(df, head_cols, aspect_cols)

    summary = {
        "n_rows": len(df), "n_pairs": int(df["pair"].nunique()),
        "head_columns": head_cols, "aspect_columns": aspect_cols,
        "feature_counts": {c: int(df[c].sum()) for c in LEXICAL_MAIN},
        "head_counts": dict(Counter(df["head_noun_specific"])),
        "targets": {}, "univariate": {},
    }
    for name in TARGETS:
        summary["targets"][name] = {
            "r2_len": float(np.average(pair_df[f"r2_{name}_len"], weights=pair_df["n"])),
            "r2_len_probe": float(np.average(pair_df[f"r2_{name}_lp"], weights=pair_df["n"])),
            "r2_all": float(np.average(pair_df[f"r2_{name}_all"], weights=pair_df["n"])),
            "r2_lex_only": float(np.average(pair_df[f"r2_{name}_lex_only"], weights=pair_df["n"])),
            "r2_lex_aspect": float(np.average(pair_df[f"r2_{name}_lex_aspect"], weights=pair_df["n"])),
            "delta_all": _weighted(pair_df[f"delta_{name}_all"], pair_df["n"]),
            "delta_all_ci": _boot_ci(pair_df, f"delta_{name}_all"),
            "delta_lex_only": _weighted(pair_df[f"delta_{name}_lex_only"], pair_df["n"]),
            "delta_lex_only_ci": _boot_ci(pair_df, f"delta_{name}_lex_only"),
            "delta_lex_aspect": _weighted(pair_df[f"delta_{name}_lex_aspect"], pair_df["n"]),
            "delta_lex_aspect_ci": _boot_ci(pair_df, f"delta_{name}_lex_aspect"),
            "delta_all_len": _weighted(pair_df[f"delta_{name}_all_len"], pair_df["n"]),
            "delta_all_len_ci": _boot_ci(pair_df, f"delta_{name}_all_len"),
            "delta_all_aspect": _weighted(pair_df[f"delta_{name}_all_aspect"], pair_df["n"]),
            "delta_all_aspect_ci": _boot_ci(pair_df, f"delta_{name}_all_aspect"),
        }
        summary["univariate"][name] = {
            f: {
                "delta": _weighted(pair_df[f"delta_{name}_uni_{f}"], pair_df["n"]),
                "ci": _boot_ci(pair_df, f"delta_{name}_uni_{f}"),
            } for f in LEXICAL_MAIN
        }

    write_csv(RESULTS / "e9_pair_metrics.csv", pair_df.to_dict("records"))
    imp = pooled_importance(df, head_cols)
    write_csv(RESULTS / "e9_feature_importance.csv", imp.to_dict("records"))
    summary["pooled_kernel_importance"] = imp.to_dict("records")
    write_json(RESULTS / "e9_summary.json", summary)

    lines = ["# E9 — lexical-context explanation", "",
             f"Rows: {len(df)}; substitutions: {df['pair'].nunique()}.", "",
             "Models are within-substitution 5-fold CV; out-of-fold R².", "",
             "| target | R² length | R² + lexical (no probe) | ΔR² vs length [95% CI] | R² length+probe | R² + lexical + probe | ΔR² vs length+probe [95% CI] |",
             "|---|---:|---:|---|---:|---:|---|"]
    for name, d in summary["targets"].items():
        lines.append(f"| {name} | {d['r2_len']:.3f} | {d['r2_lex_only']:.3f} | "
                     f"{d['delta_lex_only']:+.3f} [{d['delta_lex_only_ci'][0]:+.3f}, {d['delta_lex_only_ci'][1]:+.3f}] | "
                     f"{d['r2_len_probe']:.3f} | {d['r2_all']:.3f} | "
                     f"{d['delta_all']:+.3f} [{d['delta_all_ci'][0]:+.3f}, {d['delta_all_ci'][1]:+.3f}] |")
    lines += ["", "## Univariate ΔR² vs length+probe", "",
              "| feature | kernel | visible | total | abs kernel |",
              "|---|---:|---:|---:|---:|"]
    for f in LEXICAL_MAIN:
        vals = [summary["univariate"][t][f]["delta"] for t in TARGETS]
        lines.append(f"| {f} | " + " | ".join(f"{v:+.3f}" for v in vals) + " |")
    lines += ["", "Feature counts: " + json.dumps(summary["feature_counts"]), "",
              "Head nouns: " + json.dumps(summary["head_counts"]), "",
              "## Pooled kernel model: drop-one ΔR²", "",
              "| feature | ΔR² |", "|---|---:|"]
    for r in summary["pooled_kernel_importance"]:
        lines.append(f"| {r['feature']} | {r['drop_one_delta_r2']:+.4f} |")
    (RESULTS / "e9_summary.md").write_text("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    s = run_e9()
    for k, v in s["targets"].items():
        print(k, v)
