"""Experiment implementations E0--E9 for the lexical-offset paper.

Every experiment writes machine-readable rows to ``results/lexical`` and a
summary JSON with bootstrap confidence intervals.  The functions are deliberately
plain so that a reviewer can audit one number at a time.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.stats import spearmanr

from .common import (RESULTS, SEED_NEG, SEED_POS, TOKEN_RE, bootstrap_ci,
                     classify_edit, cosine, diff_texts, load_jsonl, replace_span,
                     safe_spearman, write_csv, write_json)
from .embed import embed_extra, embed_split
from .pairs import (ASPECTS, Corpus, EditPair, load_cad_pairs, load_cebab_corpus,
                    load_cebab_pairs, lexical_pair_counts, single_word_substitutions)
from .probes import (ConceptProbe, RatingProbe, TaskProbe, fit_concept_probe,
                     fit_rating_probe, fit_task_probe, offset_decomposition)


# --------------------------------------------------------------------------- #
# Probe bundles
# --------------------------------------------------------------------------- #

@dataclass
class ProbeBundle:
    dataset: str
    concept: ConceptProbe
    task: TaskProbe
    rating: RatingProbe | None
    P: np.ndarray
    names: list[str]
    train_n: int
    eval: dict


def build_probes(dataset: str = "cebab", train_on_originals: bool = True) -> ProbeBundle:
    meta = json.loads((RESULTS.parent.parent / "data" / dataset / "meta.json").read_text())
    names = meta["concept_names"]
    data = embed_split(dataset, "train")
    if train_on_originals:
        mask = np.array([bool((r.get("info") or {}).get("is_original", True)) for r in data["rows"]])
        if mask.sum() < 50:
            mask = np.ones(len(data["h"]), dtype=bool)
    else:
        mask = np.ones(len(data["h"]), dtype=bool)
    concept = fit_concept_probe(data["h"][mask], data["C"][mask], names)
    n_classes = int(data["y"].max() + 1)
    task = fit_task_probe(data["h"][mask], data["y"][mask], n_classes)
    rating = fit_rating_probe(data["h"][mask], data["y"][mask])
    ev_data = embed_split(dataset, "test")
    ev_mask = np.array([bool((r.get("info") or {}).get("is_original", True)) for r in ev_data["rows"]])
    if ev_mask.sum() < 20:
        ev_mask = np.ones(len(ev_data["h"]), dtype=bool)
    ev = {
        "concept": concept.auc(ev_data["h"][ev_mask], ev_data["C"][ev_mask]),
        "task": task.evaluate(ev_data["h"][ev_mask], ev_data["y"][ev_mask]),
    }
    if rating is not None:
        ev["rating"] = rating.evaluate(ev_data["h"][ev_mask], ev_data["y"][ev_mask])
    return ProbeBundle(dataset=dataset, concept=concept, task=task, rating=rating,
                       P=concept.projection_matrix(), names=names,
                       train_n=int(mask.sum()), eval=ev)


def aspect_indices(names: list[str], aspect: str) -> tuple[int, int]:
    return names.index(f"{aspect}_pos"), names.index(f"{aspect}_neg")


def integrated_task_gradient(task: TaskProbe, h0: np.ndarray, h1: np.ndarray,
                             n: int = 9) -> np.ndarray:
    """Average task gradient along the segment h0 -> h1 (a 1-D integrated gradient)."""
    ts = np.linspace(0.0, 1.0, n)[:, None]
    hs = h0[None, :] + ts * (h1 - h0)[None, :]
    return task.gradient(hs).mean(0)


def decompose_offset(h0: np.ndarray, h1: np.ndarray, bundle: ProbeBundle,
                     aspect: str | None = None) -> dict:
    """Visible/kernel decomposition for one representation offset."""
    h0 = np.asarray(h0, dtype=np.float64)
    h1 = np.asarray(h1, dtype=np.float64)
    d = h1 - h0
    norm = float(np.linalg.norm(d))
    if norm < 1e-9:
        return {}

    concept = bundle.concept
    P = bundle.P
    d_vis = d @ P.T
    d_ker = d - d_vis
    dprobe = concept.coef.astype(np.float64) @ d

    # The task instrument is a *linear* score probe (ridge on the task label).
    # A softmax classifier's expected-score gradient vanishes when the classifier
    # is confident, which would make every decomposition zero; the linear probe
    # gives a stable task direction and an exact additive decomposition.
    if bundle.rating is not None:
        u = bundle.rating.coef.astype(np.float64)
        exact = float(bundle.rating.predict(h1[None, :])[0] - bundle.rating.predict(h0[None, :])[0])
    else:
        u = bundle.task.gradient(h0[None, :])[0]
        exact = float(bundle.task.score(h1[None, :])[0] - bundle.task.score(h0[None, :])[0])
    t_vis = float(np.dot(u, d_vis))
    t_ker = float(np.dot(u, d_ker))
    abs_total = abs(t_vis) + abs(t_ker)
    task_kernel_frac = float(abs(t_ker) / abs_total) if abs_total > 1e-12 else float("nan")

    classifier_delta = float(bundle.task.score(h1[None, :])[0] - bundle.task.score(h0[None, :])[0])

    row = {
        "d_norm": norm,
        "d_vis_norm": float(np.linalg.norm(d_vis)),
        "d_ker_norm": float(np.linalg.norm(d_ker)),
        "norm_vis_frac": float(np.linalg.norm(d_vis) / norm),
        "probe_delta_norm": float(np.linalg.norm(dprobe)),
        "task_delta_exact": exact,
        "task_classifier_delta": classifier_delta,
        "task_delta_lin": float(np.dot(u, d)),
        "task_vis": t_vis,
        "task_ker": t_ker,
        "task_kernel_frac": task_kernel_frac,
        "task_kernel_share_signed": float(t_ker / (t_vis + t_ker)) if abs(t_vis + t_ker) > 1e-12 else float("nan"),
        "probe_norm_frac": float(np.linalg.norm(d_vis) / norm),
    }

    # Aspect-specific probe: only the two concept coordinates of the aspect.
    if aspect:
        pos, neg = aspect_indices(bundle.names, aspect)
        W = concept.coef[[pos, neg]].astype(np.float64)
        gram = W @ W.T
        Pa = W.T @ np.linalg.pinv(gram + 1e-6 * max(1.0, float(np.trace(gram))) * np.eye(2),
                                  rcond=1e-10) @ W
        d_vis_a = d @ Pa.T
        d_ker_a = d - d_vis_a
        ta, tka = float(np.dot(u, d_vis_a)), float(np.dot(u, d_ker_a))
        abs_a = abs(ta) + abs(tka)
        row.update({
            "probe_delta_aspect": float(dprobe[pos] - dprobe[neg]),
            "task_vis_aspect": ta,
            "task_ker_aspect": tka,
            "task_kernel_frac_aspect": float(abs(tka) / abs_a) if abs_a > 1e-12 else float("nan"),
            "norm_vis_frac_aspect": float(np.linalg.norm(d_vis_a) / norm),
        })
        p0 = concept.probs(h0[None, :])[0]
        p1 = concept.probs(h1[None, :])[0]
        row["probe_prob_delta_aspect"] = float((p1[pos] - p1[neg]) - (p0[pos] - p0[neg]))
    return row


def decompose_pair(pair: EditPair, data: dict, bundle: ProbeBundle) -> dict:
    h0 = data[pair.split]["h"][pair.original_index]
    h1 = data[pair.split]["h"][pair.edit_index]
    row = decompose_offset(h0, h1, bundle, pair.aspect)
    if not row:
        return {}
    row.update({
        "dataset": pair.dataset,
        "split": pair.split,
        "key": pair.key,
        "original_id": pair.original_id,
        "edit_id": pair.edit_id,
        "aspect": pair.aspect or "",
        "goal": pair.goal or "",
        "typology": pair.typology,
        "structure": pair.structure,
        "negation_added": int(pair.negation_added),
        "negation_removed": int(pair.negation_removed),
        "intensifier_added": int(pair.intensifier_added),
        "n_ops": pair.n_ops,
        "human_effect": pair.human_effect,
        "original_label": pair.original_label,
        "edited_label": pair.edited_label,
    })
    return row


# --------------------------------------------------------------------------- #
# E0 -- edit typology
# --------------------------------------------------------------------------- #

def run_e0(datasets: Iterable[str] = ("cebab", "imdb_cad"), n_human_sample: int = 200,
           seed: int = 0) -> dict:
    rows_all = []
    summary = {}
    for dataset in datasets:
        pairs = load_cebab_pairs() if dataset == "cebab" else load_cad_pairs()
        rows = []
        for p in pairs:
            rows.append({
                "dataset": dataset, "key": p.key, "split": p.split,
                "original_id": p.original_id, "edit_id": p.edit_id,
                "aspect": p.aspect or "", "goal": p.goal or "",
                "typology": p.typology, "structure": p.structure,
                "negation_added": int(p.negation_added),
                "negation_removed": int(p.negation_removed),
                "intensifier_added": int(p.intensifier_added),
                "n_ops": p.n_ops, "human_effect": p.human_effect,
                "original_text": p.original_text, "edited_text": p.edited_text,
                "old_tokens": " ".join(p.old_tokens), "new_tokens": " ".join(p.new_tokens),
            })
        rows_all += rows
        counts = Counter(r["typology"] for r in rows)
        summary[dataset] = {
            "n_pairs": len(rows),
            "typology_counts": dict(counts),
            "typology_fraction": {k: v / len(rows) for k, v in counts.items()},
            "negation_added": sum(r["negation_added"] for r in rows),
            "negation_removed": sum(r["negation_removed"] for r in rows),
            "human_effect_counts": dict(Counter(r["human_effect"] for r in rows)),
        }

    write_csv(RESULTS / "e0_typology_all.csv", rows_all)

    # Stratified human-check sample: 25 per typology (capped by availability),
    # 200 total, with a blank human_label column.
    rng = np.random.default_rng(seed)
    sample = []
    by_type: dict[str, list[dict]] = defaultdict(list)
    for r in rows_all:
        if r["dataset"] == "cebab":
            by_type[r["typology"]].append(r)
    per_bucket = max(1, n_human_sample // max(1, len(by_type)))
    for typ, bucket in sorted(by_type.items()):
        idx = rng.permutation(len(bucket))[:per_bucket]
        for i in idx:
            r = dict(bucket[i])
            r["auto_label"] = r["typology"]
            r["human_label"] = ""
            r["human_notes"] = ""
            sample.append(r)
    # Fill to n_human_sample with random rows if needed.
    if len(sample) < n_human_sample:
        remaining = [r for r in rows_all if r["dataset"] == "cebab" and r not in sample]
        idx = rng.permutation(len(remaining))[:n_human_sample - len(sample)]
        for i in idx:
            r = dict(remaining[i])
            r["auto_label"] = r["typology"]
            r["human_label"] = ""
            r["human_notes"] = ""
            sample.append(r)
    sample = sample[:n_human_sample]
    write_csv(RESULTS / "e0_human_check_sample.csv", sample)
    write_json(RESULTS / "e0_summary.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# E1 -- endpoints by edit type
# --------------------------------------------------------------------------- #

def _overall(rows: list[dict]) -> dict:
    def stat(name):
        vals = [r[name] for r in rows if name in r and np.isfinite(r[name])]
        if not vals:
            return None
        m, lo, hi = bootstrap_ci(vals)
        return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}
    return {
        "n": len(rows),
        "human_effect": stat("human_effect"),
        "d_norm": stat("d_norm"),
        "norm_vis_frac": stat("norm_vis_frac"),
        "probe_delta_norm": stat("probe_delta_norm"),
        "task_delta_exact": stat("task_delta_exact"),
        "task_kernel_frac": stat("task_kernel_frac"),
        "task_kernel_frac_aspect": stat("task_kernel_frac_aspect"),
        "spearman_task_human": safe_spearman([r["task_delta_exact"] for r in rows],
                                             [r["human_effect"] for r in rows]),
    }


def _aggregate(rows: list[dict], group_key: str) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(group_key, ""))].append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        def stat(name):
            vals = [r[name] for r in rs if name in r and np.isfinite(r[name])]
            if not vals:
                return None
            m, lo, hi = bootstrap_ci(vals)
            return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}
        out.append({
            "group": key, "n": len(rs),
            "human_effect": stat("human_effect"),
            "d_norm": stat("d_norm"),
            "norm_vis_frac": stat("norm_vis_frac"),
            "probe_delta_norm": stat("probe_delta_norm"),
            "probe_delta_aspect": stat("probe_delta_aspect"),
            "task_delta_exact": stat("task_delta_exact"),
            "task_classifier_delta": stat("task_classifier_delta"),
            "task_kernel_frac": stat("task_kernel_frac"),
            "task_kernel_frac_aspect": stat("task_kernel_frac_aspect"),
            "task_ker_aspect": stat("task_ker_aspect"),
            "spearman_task_human": safe_spearman([r["task_delta_exact"] for r in rs],
                                                 [r["human_effect"] for r in rs]),
        })
    return out


def run_e1(dataset: str = "cebab", bundle: ProbeBundle | None = None,
           splits: tuple[str, ...] = ("test",)) -> dict:
    bundle = bundle or build_probes(dataset)
    if dataset == "cebab":
        pairs = load_cebab_pairs(splits)
        data = {s: embed_split(dataset, s) for s in splits}
    else:
        pairs = load_cad_pairs()
        data = {"cad_pairs": embed_split(dataset, "cad_pairs")}
    rows = []
    for p in pairs:
        r = decompose_pair(p, data, bundle)
        if r:
            rows.append(r)
    write_csv(RESULTS / f"e1_pairs_{dataset}.csv", rows)
    neg = [r for r in rows if r["negation_added"] or r["negation_removed"]]
    nonneg = [r for r in rows if not (r["negation_added"] or r["negation_removed"])]
    summary = {
        "dataset": dataset,
        "probe_eval": bundle.eval,
        "n_pairs": len(rows),
        "overall": _overall(rows),
        "by_typology": _aggregate(rows, "typology"),
        "by_aspect": _aggregate(rows, "aspect"),
        "by_goal": _aggregate(rows, "goal"),
        "by_structure": _aggregate(rows, "structure"),
        "tagged": {
            "negation": _overall(neg),
            "no_negation": _overall(nonneg),
        },
    }
    write_json(RESULTS / f"e1_summary_{dataset}.json", summary)
    return summary


# --------------------------------------------------------------------------- #
# E2 -- context transplant
# --------------------------------------------------------------------------- #

ASPECT_WORDS = {
    "food": {"food", "meal", "dish", "dishes", "appetizer", "appetizers", "entree",
             "entrees", "pasta", "pizza", "steak", "sushi", "dessert", "desserts",
             "menu", "wine", "cocktail", "cocktails", "brunch", "lunch", "dinner",
             "cuisine", "flavor", "flavour", "taste", "seasoning", "ingredients",
             "portion", "portions"},
    "service": {"service", "staff", "waiter", "waiters", "waitress", "waitresses",
                "server", "servers", "host", "hostess", "manager", "bartender",
                "employees", "team"},
    "ambiance": {"ambiance", "ambience", "atmosphere", "decor", "decoration",
                 "lighting", "room", "interior", "setting", "vibe", "environment",
                 "seating"},
    "noise": {"noise", "volume", "sound", "music"},
}
ASPECT_LOOKUP = {}
for _a, _ws in ASPECT_WORDS.items():
    for _w in _ws:
        ASPECT_LOOKUP.setdefault(_w, _a)

COMMON_NOUNS = set().union(*ASPECT_WORDS.values()) | {
    "time", "experience", "place", "value", "deal", "choice", "option", "night",
    "day", "view", "location", "price", "quality", "selection", "variety", "drinks",
    "review", "movie", "film", "story", "plot", "acting", "cast", "ending", "script",
}
COPULA_CUES = {
    "was", "were", "is", "are", "be", "been", "being", "seemed", "seems", "seem",
    "felt", "feel", "feels", "looked", "looks", "look", "tasted", "tastes", "taste",
    "very", "really", "so", "too", "quite", "extremely", "incredibly", "absolutely",
    "pretty", "rather", "somewhat", "slightly", "super", "not", "'s", "am", "get",
    "got", "gets", "make", "makes", "made", "remained", "remains", "proved", "proves",
}

# Antonym pairs are data-mined from CEBaB single-token edits.  The synonym
# control is a polarity-preserving near-synonym; applying both to the *same*
# contexts is the paired design that controls for the carrier sentence.
E2_PAIRS = [
    ("good", "bad", "antonym"), ("good", "great", "synonym"),
    ("great", "terrible", "antonym"), ("great", "good", "synonym"),
    ("excellent", "terrible", "antonym"), ("excellent", "great", "synonym"),
    ("poor", "great", "antonym"), ("poor", "bad", "synonym"),
    ("wonderful", "terrible", "antonym"), ("wonderful", "great", "synonym"),
    ("slow", "fast", "antonym"), ("slow", "sluggish", "synonym"),
    ("loud", "quiet", "antonym"), ("loud", "noisy", "synonym"),
    ("bad", "good", "antonym"), ("bad", "terrible", "synonym"),
    ("delicious", "disgusting", "antonym"), ("delicious", "tasty", "synonym"),
    ("noisy", "quiet", "antonym"), ("noisy", "loud", "synonym"),
    ("friendly", "rude", "antonym"), ("friendly", "kind", "synonym"),
    ("amazing", "horrible", "antonym"), ("amazing", "great", "synonym"),
    ("horrible", "amazing", "antonym"), ("horrible", "awful", "synonym"),
    ("awful", "amazing", "antonym"), ("awful", "bad", "synonym"),
]


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _nearest_aspect(text: str, start: int, end: int, max_dist: int = 12) -> str:
    toks = _tokens(text)
    target_i = None
    for i, (_, s, _e) in enumerate(toks):
        if s <= start < _e:
            target_i = i
            break
    if target_i is None:
        return ""
    best = None
    for j, (w, _s, _e) in enumerate(toks):
        aspect = ASPECT_LOOKUP.get(w.lower())
        if aspect is None:
            continue
        dist = abs(j - target_i)
        if dist <= max_dist and (best is None or dist < best[0]):
            best = (dist, aspect)
    return best[1] if best else ""


def _is_candidate(tokens: list[tuple[str, int, int]], i: int) -> bool:
    w = tokens[i][0].lower()
    if w in {"no", "not", "n't", "never"}:
        return False
    prev = [t[0].lower() for t in tokens[max(0, i - 2):i]]
    nxt = [t[0].lower() for t in tokens[i + 1:i + 3]]
    if prev and prev[-1] in COPULA_CUES:
        return True
    if nxt and nxt[0] in COMMON_NOUNS:
        return True
    if i == 0 and (len(tokens) == 1 or tokens[1][0] in ".!?,"):
        return True
    if prev and prev[-1] in {",", ";", ":"} and (not nxt or nxt[0] in ".!?,"):
        return True
    if prev and prev[-1] in {"a", "an", "the", "this", "that", "our", "their",
                             "my", "your", "its"} and nxt and nxt[0] in COMMON_NOUNS:
        return True
    return False


def mine_transplant_contexts(source: str, corpus: Corpus, max_contexts: int = 160,
                             min_tokens: int = 5, max_tokens: int = 90,
                             seed: int = 0) -> list[dict]:
    """Sentences containing exactly one adjectival occurrence of ``source``."""
    contexts = []
    seen = set()
    for ci, text in enumerate(corpus.texts):
        toks = _tokens(text)
        if not (min_tokens <= len(toks) <= max_tokens):
            continue
        idx = [i for i, (w, _s, _e) in enumerate(toks) if w.lower() == source]
        if len(idx) != 1:
            continue
        i = idx[0]
        if not _is_candidate(toks, i):
            continue
        start, end = toks[i][1], toks[i][2]
        if text in seen:
            continue
        seen.add(text)
        contexts.append({
            "corpus_index": ci, "text": text, "start": start, "end": end,
            "aspect": _nearest_aspect(text, start, end),
        })
    if len(contexts) > max_contexts:
        rng = np.random.default_rng(seed)
        by_aspect: dict[str, list[dict]] = defaultdict(list)
        for c in contexts:
            by_aspect[c["aspect"]].append(c)
        for bucket in by_aspect.values():
            rng.shuffle(bucket)
        selected = []
        while len(selected) < max_contexts and any(by_aspect.values()):
            for key in sorted(by_aspect):
                if by_aspect[key] and len(selected) < max_contexts:
                    selected.append(by_aspect[key].pop())
        contexts = selected
    return contexts


def _replace_case(text: str, start: int, end: int, target: str) -> str:
    original = text[start:end]
    if original.isupper():
        replacement = target.upper()
    elif original[:1].isupper():
        replacement = target.capitalize()
    else:
        replacement = target
    return replace_span(text, start, end, replacement)


def _transplant_rows(source: str, target: str, kind: str, contexts: list[dict],
                     corpus: Corpus, bundle: ProbeBundle,
                     fallback_aspect: str = "") -> tuple[list[dict], dict]:
    edited = [_replace_case(c["text"], c["start"], c["end"], target) for c in contexts]
    h0 = np.asarray([corpus.h[c["corpus_index"]] for c in contexts], dtype=np.float64)
    h1 = embed_extra(f"e2_{source}_{target}", edited).astype(np.float64)
    rows = []
    dker, dvis, task, tvis, tker, probe, probe_vec = [], [], [], [], [], [], []
    for i, c in enumerate(contexts):
        aspect = c["aspect"] or fallback_aspect
        row = decompose_offset(h0[i], h1[i], bundle, aspect)
        if not row:
            continue
        d = h1[i] - h0[i]
        d_vis = d @ bundle.P.T
        d_ker = d - d_vis
        dker.append(d_ker)
        dvis.append(d_vis)
        task.append(row["task_delta_exact"])
        tvis.append(row["task_vis"])
        tker.append(row["task_ker"])
        probe.append(row["probe_delta_norm"])
        probe_vec.append(bundle.concept.coef.astype(np.float64) @ d)
        row.update({
            "source": source, "target": target, "kind": kind,
            "pair": f"{source}->{target}", "context_index": i,
            "corpus_index": c["corpus_index"], "context_aspect": c["aspect"],
            "context_text": c["text"], "edited_text": edited[i],
        })
        rows.append(row)
    vectors = {
        "d_ker": np.stack(dker) if dker else np.zeros((0, bundle.P.shape[0])),
        "d_vis": np.stack(dvis) if dvis else np.zeros((0, bundle.P.shape[0])),
        "task_delta": np.asarray(task), "task_vis": np.asarray(tvis),
        "task_ker": np.asarray(tker), "probe_delta": np.asarray(probe),
        "probe_vec": np.stack(probe_vec) if probe_vec else np.zeros((0, bundle.concept.k)),
        "contexts": np.asarray([c["text"] for c in contexts], dtype=object),
    }
    return rows, vectors


def _pair_summary(rows: list[dict], vectors: dict | None = None) -> dict:
    if len(rows) < 3:
        return {}
    task = np.asarray([r["task_delta_exact"] for r in rows], dtype=float)
    tvis = np.asarray([r["task_vis"] for r in rows], dtype=float)
    tker = np.asarray([r["task_ker"] for r in rows], dtype=float)
    probe = np.asarray([r["probe_delta_norm"] for r in rows], dtype=float)
    var_task = float(np.var(task, ddof=1))
    var_vis = float(np.var(tvis, ddof=1))
    var_ker = float(np.var(tker, ddof=1))
    cov = float(np.cov(tvis, tker, ddof=1)[0, 1]) if len(rows) > 1 else float("nan")

    residual_sd = float("nan")
    r2 = float("nan")
    if len(rows) >= 5 and np.std(probe) > 1e-9:
        slope, intercept = np.polyfit(probe, task, 1)
        resid = task - (slope * probe + intercept)
        residual_sd = float(np.std(resid, ddof=2))
        r2 = float(1.0 - np.var(resid) / var_task) if var_task > 0 else float("nan")

    # Non-parametric control: spread of the task effect inside bins of the
    # (scalar) probe change.  This is the "matched probe score" quantity.
    matched_sd = float("nan")
    if len(rows) >= 10 and np.std(probe) > 1e-9:
        edges = np.quantile(probe, np.linspace(0, 1, 6))
        edges = np.unique(edges)
        if len(edges) >= 3:
            bins = np.clip(np.digitize(probe, edges[1:-1]), 0, len(edges) - 2)
            sds, weights = [], []
            for b in range(len(edges) - 1):
                x = task[bins == b]
                if len(x) >= 3:
                    sds.append(float(np.std(x, ddof=1)))
                    weights.append(len(x))
            if sds:
                matched_sd = float(np.average(sds, weights=weights))

    # Match on the *full* probe output vector (not just its norm): for each
    # context, compare its task effect with the k contexts whose probe-visible
    # change is closest.  This is the most direct "same probe value, different
    # meaning" test.
    knn_sd = float("nan")
    knn_dist = float("nan")
    if vectors is not None and len(vectors.get("probe_vec", [])) == len(rows):
        from scipy.spatial.distance import cdist
        X = np.asarray(vectors["probe_vec"], dtype=float)
        if len(X) >= 12 and X.shape[1] > 0:
            D = cdist(X, X)
            np.fill_diagonal(D, np.inf)
            k = min(10, len(X) - 1)
            nn = np.argsort(D, axis=1)[:, :k]
            sds = [float(np.std(task[row], ddof=1)) for row in nn]
            knn_sd = float(np.mean(sds))
            knn_dist = float(np.mean(np.take_along_axis(D, nn, axis=1)))

    # Spread at matched *probe-predicted task effect* (the scalar the probe
    # actually reads out through the task head).
    matched_vis_sd = float("nan")
    if len(rows) >= 10 and np.std(tvis) > 1e-9:
        edges = np.unique(np.quantile(tvis, np.linspace(0, 1, 6)))
        if len(edges) >= 3:
            bins = np.clip(np.digitize(tvis, edges[1:-1]), 0, len(edges) - 2)
            sds, weights = [], []
            for b in range(len(edges) - 1):
                x = task[bins == b]
                if len(x) >= 3:
                    sds.append(float(np.std(x, ddof=1)))
                    weights.append(len(x))
            if sds:
                matched_vis_sd = float(np.average(sds, weights=weights))

    maj = np.sign(np.median(task)) or 1.0
    nonzero = task[np.abs(task) > 1e-9]
    sign_flip = float(np.mean(np.sign(nonzero) != maj)) if len(nonzero) else float("nan")

    return {
        "n": len(rows),
        "task_mean": float(np.mean(task)),
        "task_sd": float(np.std(task, ddof=1)),
        "task_iqr": float(np.quantile(task, 0.75) - np.quantile(task, 0.25)),
        "task_vis_sd": float(np.std(tvis, ddof=1)),
        "task_ker_sd": float(np.std(tker, ddof=1)),
        "task_ker_abs_mean": float(np.mean(np.abs(tker))),
        "task_min": float(np.min(task)),
        "task_max": float(np.max(task)),
        "abs_task_mean": float(np.mean(np.abs(task))),
        "probe_delta_mean": float(np.mean(probe)),
        "probe_delta_sd": float(np.std(probe, ddof=1)),
        "probe_delta_cv": float(np.std(probe, ddof=1) / max(abs(np.mean(probe)), 1e-9)),
        "var_task": var_task,
        "var_vis": var_vis,
        "var_ker": var_ker,
        "cov_vis_ker": cov,
        "var_vis_share": var_vis / var_task if var_task > 0 else float("nan"),
        "var_ker_share": var_ker / var_task if var_task > 0 else float("nan"),
        "cov_share": 2 * cov / var_task if var_task > 0 else float("nan"),
        "residual_sd": residual_sd,
        "residual_sd_ratio": residual_sd / np.std(task, ddof=1) if np.std(task, ddof=1) > 0 else float("nan"),
        "probe_r2": r2,
        "matched_task_sd": matched_sd,
        "matched_task_sd_ratio": matched_sd / np.std(task, ddof=1) if np.std(task, ddof=1) > 0 else float("nan"),
        "matched_task_sd_on_vis": matched_vis_sd,
        "knn_matched_task_sd": knn_sd,
        "knn_probe_dist": knn_dist,
        "rho_probe_task": safe_spearman(probe, task),
        "sign_flip_rate": sign_flip,
        "mean_kernel_frac": float(np.mean([r["task_kernel_frac"] for r in rows
                                           if np.isfinite(r["task_kernel_frac"])])),
        "mean_norm_vis_frac": float(np.mean([r["norm_vis_frac"] for r in rows])),
    }


def run_e2(max_contexts: int = 160, min_contexts: int = 15, seed: int = 0) -> dict:
    bundle = build_probes("cebab")
    corpus = load_cebab_corpus()
    pairs = load_cebab_pairs(["train", "test"])

    # Data-mined fallback aspect for each substitution.
    aspect_by_sub: dict[tuple[str, str], str] = {}
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for p in pairs:
        for src, tgt, _, _ in single_word_substitutions(p.original_text, p.edited_text):
            counts[(src, tgt)][p.aspect] += 1
    for key, c in counts.items():
        aspect_by_sub[key] = c.most_common(1)[0][0]

    # Mine contexts once per source word; antonym and synonym share them.
    sources = sorted({s for s, _t, _k in E2_PAIRS})
    context_bank = {s: mine_transplant_contexts(s, corpus, max_contexts=max_contexts,
                                                 seed=seed) for s in sources}

    all_rows = []
    summaries = []
    vector_dir = RESULTS / "e2_vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)
    for source, target, kind in E2_PAIRS:
        contexts = context_bank[source]
        if len(contexts) < min_contexts:
            summaries.append({"source": source, "target": target, "kind": kind,
                              "n": len(contexts), "skipped": True})
            continue
        fallback = aspect_by_sub.get((source, target), "")
        rows, vectors = _transplant_rows(source, target, kind, contexts, corpus,
                                         bundle, fallback)
        if len(rows) < min_contexts:
            continue
        all_rows.extend(rows)
        summ = _pair_summary(rows, vectors)
        summ.update({"source": source, "target": target, "kind": kind,
                     "fallback_aspect": fallback, "skipped": False})
        summaries.append(summ)
        np.savez_compressed(vector_dir / f"{source}_to_{target}.npz", **vectors)

    # Paired antonym-vs-synonym comparison on the *same* contexts.
    by_source: dict[str, dict[str, dict]] = defaultdict(dict)
    for s in summaries:
        if not s.get("skipped"):
            by_source[s["source"]][s["kind"]] = s
    paired = []
    row_by_pair = defaultdict(list)
    for r in all_rows:
        row_by_pair[r["pair"]].append(r)
    for source, kinds in sorted(by_source.items()):
        if "antonym" not in kinds or "synonym" not in kinds:
            continue
        a, syn = kinds["antonym"], kinds["synonym"]
        ra = sorted(row_by_pair[f"{source}->{a['target']}"], key=lambda r: r["context_index"])
        rs = sorted(row_by_pair[f"{source}->{syn['target']}"], key=lambda r: r["context_index"])
        m = min(len(ra), len(rs))
        ra, rs = ra[:m], rs[:m]
        d_abs = np.asarray([abs(x["task_delta_exact"]) - abs(y["task_delta_exact"])
                            for x, y in zip(ra, rs)])
        d_ker = np.asarray([x["task_ker"] - y["task_ker"] for x, y in zip(ra, rs)])
        d_abs_ker = np.abs(d_ker)
        d_frac = np.asarray([x["task_kernel_frac"] - y["task_kernel_frac"]
                             for x, y in zip(ra, rs) if np.isfinite(x["task_kernel_frac"]) and np.isfinite(y["task_kernel_frac"])])
        paired.append({
            "source": source,
            "antonym": f"{source}->{a['target']}",
            "synonym": f"{source}->{syn['target']}",
            "n_contexts": m,
            "abs_task_diff": float(np.mean(d_abs)),
            "abs_task_diff_ci": list(bootstrap_ci(d_abs)[1:]),
            "task_ker_diff": float(np.mean(d_ker)),
            "task_ker_diff_ci": list(bootstrap_ci(d_ker)[1:]),
            "abs_task_ker_diff": float(np.mean(d_abs_ker)),
            "abs_task_ker_diff_ci": list(bootstrap_ci(d_abs_ker)[1:]),
            "kernel_frac_diff": float(np.mean(d_frac)) if len(d_frac) else float("nan"),
            "kernel_frac_diff_ci": list(bootstrap_ci(d_frac)[1:]) if len(d_frac) else [float("nan")] * 2,
            "antonym_residual_sd": a["residual_sd"],
            "synonym_residual_sd": syn["residual_sd"],
            "antonym_matched_task_sd": a["matched_task_sd"],
            "synonym_matched_task_sd": syn["matched_task_sd"],
            "antonym_matched_task_sd_on_vis": a.get("matched_task_sd_on_vis"),
            "synonym_matched_task_sd_on_vis": syn.get("matched_task_sd_on_vis"),
            "antonym_knn_matched_task_sd": a.get("knn_matched_task_sd"),
            "synonym_knn_matched_task_sd": syn.get("knn_matched_task_sd"),
            "antonym_task_ker_sd": a.get("task_ker_sd"),
            "synonym_task_ker_sd": syn.get("task_ker_sd"),
            "ker_sd_ratio": (a.get("task_ker_sd") / syn.get("task_ker_sd")
                             if syn.get("task_ker_sd") else float("nan")),
            "ker_per_probe_ratio": ((a.get("task_ker_sd") / max(a.get("probe_delta_mean"), 1e-9))
                                    / (syn.get("task_ker_sd") / max(syn.get("probe_delta_mean"), 1e-9))
                                    if syn.get("task_ker_sd") else float("nan")),
            "antonym_var_ker_share": a["var_ker_share"],
            "synonym_var_ker_share": syn["var_ker_share"],
            "antonym_probe_r2": a["probe_r2"],
            "synonym_probe_r2": syn["probe_r2"],
        })

    # Probe-range matched control: restrict antonym carriers to the probe-change
    # range spanned by the synonym swap.  This tests whether the raw antonym /
    # synonym difference is just an effect-size difference.
    range_matched = []
    for source, kinds in sorted(by_source.items()):
        if "antonym" not in kinds or "synonym" not in kinds:
            continue
        ra = sorted(row_by_pair[f"{source}->{kinds['antonym']['target']}"],
                    key=lambda r: r["context_index"])
        rs = sorted(row_by_pair[f"{source}->{kinds['synonym']['target']}"],
                    key=lambda r: r["context_index"])
        lo = min(r["probe_delta_norm"] for r in rs)
        hi = max(r["probe_delta_norm"] for r in rs)
        match = [r for r in ra if lo <= r["probe_delta_norm"] <= hi]
        if len(match) < 5:
            continue
        ker_a = np.asarray([r["task_ker"] for r in match], float)
        ker_s = np.asarray([r["task_ker"] for r in rs], float)
        range_matched.append({
            "source": source,
            "n_synonym": len(rs),
            "n_matched_antonym": len(match),
            "antonym_probe_mean_matched": float(np.mean([r["probe_delta_norm"] for r in match])),
            "synonym_probe_mean": float(np.mean([r["probe_delta_norm"] for r in rs])),
            "antonym_ker_sd_matched": float(np.std(ker_a, ddof=1)),
            "synonym_ker_sd": float(np.std(ker_s, ddof=1)),
            "ker_sd_ratio_matched": float(np.std(ker_a, ddof=1) / np.std(ker_s, ddof=1))
            if np.std(ker_s, ddof=1) > 0 else float("nan"),
            "antonym_abs_ker_mean_matched": float(np.mean(np.abs(ker_a))),
            "synonym_abs_ker_mean": float(np.mean(np.abs(ker_s))),
        })

    write_csv(RESULTS / "e2_contexts_cebab.csv", all_rows)
    write_csv(RESULTS / "e2_pairs_cebab.csv", summaries)
    write_json(RESULTS / "e2_summary.json", {
        "probe_eval": bundle.eval,
        "corpus_size": len(corpus),
        "max_contexts_per_pair": max_contexts,
        "min_contexts": min_contexts,
        "pairs": summaries,
        "paired": paired,
        "range_matched": range_matched,
        "n_rows": len(all_rows),
    })

    # Human/grammar audit sample: 5 transplants per pair, blank check columns.
    sample = []
    for pair, rows in row_by_pair.items():
        for r in rows[:5]:
            sample.append({
                "pair": pair, "kind": r["kind"], "context_aspect": r["context_aspect"],
                "original": r["context_text"], "transplanted": r["edited_text"],
                "acceptable_grammar": "", "same_meaning_as_intended": "", "notes": "",
            })
    write_csv(RESULTS / "e2_grammar_sample.csv", sample)
    return {
        "pairs": summaries,
        "paired": paired,
        "range_matched": range_matched,
        "n_rows": len(all_rows),
    }


# --------------------------------------------------------------------------- #
# E3 -- negation vs antonym at matched probe score
# --------------------------------------------------------------------------- #

E3_GROUPS = {
    "food": [("good", "bad"), ("great", "terrible"), ("excellent", "awful"),
             ("delicious", "disgusting"), ("tasty", "bland"), ("amazing", "horrible")],
    "service": [("good", "bad"), ("great", "terrible"), ("friendly", "rude"),
                ("attentive", "inattentive"), ("fast", "slow"), ("helpful", "unhelpful")],
    "ambiance": [("good", "bad"), ("great", "terrible"), ("cozy", "cramped"),
                 ("romantic", "dull"), ("pleasant", "unpleasant"), ("beautiful", "ugly")],
    "noise": [("quiet", "loud"), ("soft", "deafening"), ("pleasant", "annoying"),
              ("acceptable", "unbearable"), ("muffled", "piercing"), ("calm", "chaotic")],
}

E3_TEMPLATES = {
    "food": ["The food was {w}.", "Overall, the food was {w}.",
             "I thought the food was {w}.", "The food here is {w}."],
    "service": ["The service was {w}.", "Overall, the service was {w}.",
                "I thought the service was {w}.", "The service here is {w}."],
    "ambiance": ["The ambiance was {w}.", "Overall, the ambiance was {w}.",
                 "I thought the ambiance was {w}.", "The ambiance here is {w}."],
    "noise": ["The restaurant was {w}.", "Overall, the restaurant was {w}.",
              "I thought the restaurant was {w}.", "The restaurant here is {w}."],
}


def _e3_texts() -> list[dict]:
    triples = []
    for aspect, pairs in E3_GROUPS.items():
        for ti, template in enumerate(E3_TEMPLATES[aspect]):
            for pos, neg in pairs:
                # positive -> negation / antonym
                triples.append({
                    "aspect": aspect, "template_id": ti, "pos": pos, "neg": neg,
                    "direction": "pos_to_neg",
                    "base": template.format(w=pos),
                    "negated": template.format(w=f"not {pos}"),
                    "antonym": template.format(w=neg),
                })
                # negative -> negation / antonym
                triples.append({
                    "aspect": aspect, "template_id": ti, "pos": pos, "neg": neg,
                    "direction": "neg_to_pos",
                    "base": template.format(w=neg),
                    "negated": template.format(w=f"not {neg}"),
                    "antonym": template.format(w=pos),
                })
    return triples


def _negation_natural_triples() -> list[dict]:
    """Minimal natural 'not X' edits in CEBaB, with a same-context antonym swap.

    This is deliberately conservative: the edit must add a single negator (or
    replace an intensifier with one) directly before a sentiment adjective, and
    the adjective must have a data-mined antonym.
    """
    pairs = load_cebab_pairs(["train", "test"])
    # data-mined antonyms: positive source -> negative target, and vice versa
    from collections import Counter as _C
    ant_map: dict[str, _C] = defaultdict(_C)
    for p in pairs:
        for src, tgt, _, _ in single_word_substitutions(p.original_text, p.edited_text):
            src_pos, src_neg = src in SEED_POS, src in SEED_NEG
            tgt_pos, tgt_neg = tgt in SEED_POS, tgt in SEED_NEG
            if (src_pos and tgt_neg) or (src_neg and tgt_pos):
                ant_map[src][tgt] += 1
    out = []
    for p in pairs:
        if not p.negation_added or p.n_ops > 2:
            continue
        ops = diff_texts(p.original_text, p.edited_text)
        adjective = None
        for op in ops:
            if "not" in op.new_tokens or "n't" in " ".join(op.new_tokens):
                toks = list(TOKEN_RE.finditer(p.edited_text))
                for i, m in enumerate(toks):
                    if m.group(0).lower() in {"not", "n't"} and i + 1 < len(toks):
                        cand = toks[i + 1].group(0).lower()
                        if cand in SEED_POS or cand in SEED_NEG:
                            adjective = cand
                            break
            if adjective:
                break
        if not adjective or adjective not in ant_map:
            continue
        ant = ant_map[adjective].most_common(1)[0][0]
        # Find the adjective in the original text and replace it there.
        m = None
        for mm in TOKEN_RE.finditer(p.original_text):
            if mm.group(0).lower() == adjective:
                m = mm
                break
        if m is None:
            continue
        out.append({
            "aspect": p.aspect, "template_id": -1, "pos": adjective, "neg": ant,
            "direction": "natural",
            "base": p.original_text,
            "negated": p.edited_text,
            "antonym": replace_span(p.original_text, m.start(), m.end(), ant),
            "source_key": p.key,
            "human_effect": p.human_effect,
        })
    return out


def _run_e3_triples(triples: list[dict], bundle: ProbeBundle, tag: str) -> tuple[list[dict], dict, dict]:
    texts = []
    for t in triples:
        texts += [t["base"], t["negated"], t["antonym"]]
    unique = list(dict.fromkeys(texts))
    index = {t: i for i, t in enumerate(unique)}
    H = embed_extra(f"e3_{tag}", unique).astype(np.float64)

    rows = []
    vectors = {"dker_neg": [], "dker_ant": []}
    for t in triples:
        h0, hn, ha = H[index[t["base"]]], H[index[t["negated"]]], H[index[t["antonym"]]]
        mn = decompose_offset(h0, hn, bundle, t["aspect"])
        ma = decompose_offset(h0, ha, bundle, t["aspect"])
        if not mn or not ma:
            continue
        d_neg = hn - h0
        d_ant = ha - h0
        dker_neg = d_neg - d_neg @ bundle.P.T
        dker_ant = d_ant - d_ant @ bundle.P.T
        row = dict(t)
        row.update({
            "delta_s_neg": mn.get("probe_delta_aspect"),
            "delta_s_ant": ma.get("probe_delta_aspect"),
            "task_delta_neg": mn["task_delta_exact"],
            "task_delta_ant": ma["task_delta_exact"],
            "task_vis_neg": mn["task_vis"], "task_vis_ant": ma["task_vis"],
            "task_ker_neg": mn["task_ker"], "task_ker_ant": ma["task_ker"],
            "task_ker_aspect_neg": mn.get("task_ker_aspect"),
            "task_vis_aspect_neg": mn.get("task_vis_aspect"),
            "norm_ker_neg": mn["d_ker_norm"], "norm_ker_ant": ma["d_ker_norm"],
            "norm_vis_neg": mn["d_vis_norm"], "norm_vis_ant": ma["d_vis_norm"],
            "cos_ker": cosine(dker_neg, dker_ant),
            "cos_full": cosine(d_neg, d_ant),
            "abs_task_diff": abs(mn["task_delta_exact"]) - abs(ma["task_delta_exact"]),
            "matched_probe_gap": abs((mn.get("probe_delta_aspect") or 0.0)
                                     - (ma.get("probe_delta_aspect") or 0.0)),
            "kernel_frac_neg": mn["task_kernel_frac"],
            "kernel_frac_ant": ma["task_kernel_frac"],
        })
        rows.append(row)
        vectors["dker_neg"].append(dker_neg)
        vectors["dker_ant"].append(dker_ant)

    matched = [r for r in rows if r["matched_probe_gap"] <= 0.5]
    def summ(rs):
        if not rs:
            return {"n": 0}
        def stat(k):
            vals = [r[k] for r in rs if r[k] is not None and np.isfinite(r[k])]
            if not vals:
                return None
            m, lo, hi = bootstrap_ci(vals)
            return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}
        return {
            "n": len(rs),
            "delta_s_neg": stat("delta_s_neg"), "delta_s_ant": stat("delta_s_ant"),
            "task_delta_neg": stat("task_delta_neg"), "task_delta_ant": stat("task_delta_ant"),
            "abs_task_diff": stat("abs_task_diff"),
            "cos_ker": stat("cos_ker"), "cos_full": stat("cos_full"),
            "norm_ker_neg": stat("norm_ker_neg"), "norm_ker_ant": stat("norm_ker_ant"),
            "matched_probe_gap": stat("matched_probe_gap"),
            "kernel_frac_neg": stat("kernel_frac_neg"),
            "kernel_frac_ant": stat("kernel_frac_ant"),
            "corr_task_neg_ant": safe_spearman([r["task_delta_neg"] for r in rs],
                                               [r["task_delta_ant"] for r in rs]),
            "corr_delta_s_neg_ant": safe_spearman([r["delta_s_neg"] for r in rs],
                                                  [r["delta_s_ant"] for r in rs]),
            "corr_task_neg_human": safe_spearman([r["task_delta_neg"] for r in rs if "human_effect" in r],
                                                  [r["human_effect"] for r in rs if "human_effect" in r]),
            "corr_ker_neg_human": safe_spearman([r["task_ker_neg"] for r in rs if "human_effect" in r],
                                                 [r["human_effect"] for r in rs if "human_effect" in r]),
            "corr_vis_neg_human": safe_spearman([r["task_vis_neg"] for r in rs if "human_effect" in r],
                                                 [r["human_effect"] for r in rs if "human_effect" in r]),
            "corr_ker_aspect_neg_human": safe_spearman(
                [r["task_ker_aspect_neg"] for r in rs
                 if "human_effect" in r and r.get("task_ker_aspect_neg") is not None],
                [r["human_effect"] for r in rs
                 if "human_effect" in r and r.get("task_ker_aspect_neg") is not None]),
        }

    return rows, vectors, {"all": summ(rows), "matched_probe_0.5": summ(matched)}


def _run_e3_pairwise(rows: list[dict], vectors: dict, threshold: float = 0.3) -> dict:
    """Compare kernel directions for edits matched on probe score.

    Within a (aspect, template, direction) cell we compare:
      neg-neg : two negations of different adjectives   (same route)
      ant-ant : two antonym substitutions                (same route)
      neg-ant : a negation and an antonym                (different routes)
    only for pairs whose scalar probe change differs by at most ``threshold``.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["aspect"], r["template_id"], r["direction"])].append(i)
    combos = {"neg-neg": [], "ant-ant": [], "neg-ant": []}
    task_combo = {"neg-neg": [], "ant-ant": [], "neg-ant": []}
    gaps = {"neg-neg": [], "ant-ant": [], "neg-ant": []}
    for _key, idxs in groups.items():
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                a, b = rows[i], rows[j]
                # within-route: same edit kind; cross-route: both directions
                pairs = [
                    ("neg-neg", a["delta_s_neg"], b["delta_s_neg"],
                     vectors["dker_neg"][i], vectors["dker_neg"][j],
                     abs(a["task_delta_neg"]), abs(b["task_delta_neg"])),
                    ("ant-ant", a["delta_s_ant"], b["delta_s_ant"],
                     vectors["dker_ant"][i], vectors["dker_ant"][j],
                     abs(a["task_delta_ant"]), abs(b["task_delta_ant"])),
                    ("neg-ant", a["delta_s_neg"], b["delta_s_ant"],
                     vectors["dker_neg"][i], vectors["dker_ant"][j],
                     abs(a["task_delta_neg"]), abs(b["task_delta_ant"])),
                    ("neg-ant", a["delta_s_ant"], b["delta_s_neg"],
                     vectors["dker_ant"][i], vectors["dker_neg"][j],
                     abs(a["task_delta_ant"]), abs(b["task_delta_neg"])),
                ]
                for combo, sa, sb, va, vb, ta, tb in pairs:
                    if sa is None or sb is None:
                        continue
                    gap = abs(sa - sb)
                    if gap > threshold:
                        continue
                    c = cosine(va, vb)
                    if np.isfinite(c):
                        combos[combo].append(c)
                        task_combo[combo].append(abs(ta - tb))
                        gaps[combo].append(gap)
    out = {}
    for combo in combos:
        vals = combos[combo]
        tvals = task_combo[combo]
        out[combo] = {
            "n_pairs": len(vals),
            "mean_cos_ker": float(np.mean(vals)) if vals else float("nan"),
            "cos_ker_ci": list(bootstrap_ci(vals)[1:]) if vals else [float("nan")] * 2,
            "mean_abs_task_diff": float(np.mean(tvals)) if tvals else float("nan"),
            "abs_task_diff_ci": list(bootstrap_ci(tvals)[1:]) if tvals else [float("nan")] * 2,
            "mean_probe_gap": float(np.mean(gaps[combo])) if gaps[combo] else float("nan"),
        }
    return out


def run_e3() -> dict:
    bundle = build_probes("cebab")
    triples = _e3_texts()
    rows, vectors, summary = _run_e3_triples(triples, bundle, "templates")
    pairwise = _run_e3_pairwise(rows, vectors)
    natural = _negation_natural_triples()
    if natural:
        nrows, nvectors, nsummary = _run_e3_triples(natural, bundle, "natural")
        npairwise = _run_e3_pairwise(nrows, nvectors)
    else:
        nrows, nsummary, npairwise = [], {"all": {"n": 0}, "matched_probe_0.5": {"n": 0}}, {}
    write_csv(RESULTS / "e3_triples_templates.csv", rows)
    write_csv(RESULTS / "e3_triples_natural.csv", nrows)
    out = {
        "probe_eval": bundle.eval,
        "templates": summary,
        "templates_pairwise": pairwise,
        "natural": nsummary,
        "natural_pairwise": npairwise,
        "n_templates": len(rows),
        "n_natural": len(nrows),
    }
    write_json(RESULTS / "e3_summary.json", out)
    return out


# --------------------------------------------------------------------------- #
# E5 -- kernel -> task effect, with withheld probes
# --------------------------------------------------------------------------- #

def _mean_ci(vals: list[float]) -> dict:
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    m, lo, hi = bootstrap_ci(vals)
    return {"mean": m, "lo": lo, "hi": hi, "n": len(vals)}


def run_e5(dataset: str = "cebab", n_random: int = 5, seed: int = 0) -> dict:
    """How much of the natural-edit task effect survives in ker(C)?

    Probe configurations:
      full          all concepts supervised
      aspect_only   only the edited aspect's two coordinates
      leave_aspect  all concepts except the edited aspect (the aspect is withheld)
      leave_one     all concepts except one coordinate
      random_k      a random subset of the same size as leave_aspect (control)
    """
    bundle = build_probes(dataset)
    train = embed_split(dataset, "train")
    meta = json.loads((RESULTS.parent.parent / "data" / dataset / "meta.json").read_text())
    names = meta["concept_names"]
    mask = np.array([bool((r.get("info") or {}).get("is_original", True)) for r in train["rows"]])
    if mask.sum() < 50:
        mask = np.ones(len(train["h"]), dtype=bool)

    if dataset == "cebab":
        pairs = load_cebab_pairs(["test"])
        data = {"test": embed_split(dataset, "test")}
    else:
        pairs = load_cad_pairs()
        data = {"cad_pairs": embed_split(dataset, "cad_pairs")}

    def subset_bundle(keep: list[int]) -> ProbeBundle:
        sub_names = [names[i] for i in keep]
        concept = fit_concept_probe(train["h"][mask], train["C"][mask][:, keep], sub_names)
        return ProbeBundle(dataset=dataset, concept=concept, task=bundle.task,
                           rating=bundle.rating, P=concept.projection_matrix(),
                           names=sub_names, train_n=int(mask.sum()), eval={})

    def kernel_fracs(sb: ProbeBundle, selected) -> list[float]:
        out = []
        for p in selected:
            h0 = data[p.split]["h"][p.original_index]
            h1 = data[p.split]["h"][p.edit_index]
            row = decompose_offset(h0, h1, sb, None)
            if row and np.isfinite(row["task_kernel_frac"]):
                out.append(row["task_kernel_frac"])
        return out

    full_rows = []
    for p in pairs:
        row = decompose_pair(p, data, bundle)
        if row:
            full_rows.append({**row, "aspect": p.aspect, "goal": p.goal, "typology": p.typology})
    full_frac = [r["task_kernel_frac"] for r in full_rows if np.isfinite(r["task_kernel_frac"])]
    aspect_frac = [r["task_kernel_frac_aspect"] for r in full_rows
                   if "task_kernel_frac_aspect" in r and np.isfinite(r["task_kernel_frac_aspect"])]

    result = {
        "dataset": dataset,
        "probe_eval": bundle.eval,
        "n_pairs": len(full_rows),
        "full": _mean_ci(full_frac),
        "aspect_only": _mean_ci(aspect_frac),
        "leave_aspect_out": {},
        "leave_one_out": {},
        "random_subset": {},
    }

    for a in ASPECTS if dataset == "cebab" else [None]:
        if a is None:
            keep = list(range(len(names)))
            selected = pairs
        else:
            pos, neg = aspect_indices(names, a)
            keep = [i for i in range(len(names)) if i not in {pos, neg}]
            selected = [p for p in pairs if p.aspect == a]
        sb = subset_bundle(keep)
        result["leave_aspect_out"][a or "all"] = _mean_ci(kernel_fracs(sb, selected))

    for j, name in enumerate(names):
        aspect = name.rsplit("_", 1)[0]
        polarity = name.rsplit("_", 1)[1]
        selected = [p for p in pairs if p.aspect == aspect
                    and ((polarity == "pos" and p.goal == "Positive")
                         or (polarity == "neg" and p.goal == "Negative"))]
        if len(selected) < 10:
            continue
        keep = [i for i in range(len(names)) if i != j]
        sb = subset_bundle(keep)
        result["leave_one_out"][name] = _mean_ci(kernel_fracs(sb, selected))

    rng = np.random.default_rng(seed)
    k = 6 if dataset == "cebab" else 8
    vals = []
    for _ in range(n_random):
        keep = sorted(rng.choice(len(names), size=min(k, len(names) - 1), replace=False).tolist())
        vals += kernel_fracs(subset_bundle(keep), pairs)
    result["random_subset"] = {f"k={k}": _mean_ci(vals)}

    write_json(RESULTS / f"e5_summary_{dataset}.json", result)
    return result


# --------------------------------------------------------------------------- #
# E6 -- CAD replication
# --------------------------------------------------------------------------- #

def run_e6() -> dict:
    """Side-by-side CEBaB / CAD comparison, plus task-probe transfer to CAD."""
    cebab = json.loads((RESULTS / "e1_summary_cebab.json").read_text())
    cad = json.loads((RESULTS / "e1_summary_imdb_cad.json").read_text())

    bundle = build_probes("imdb_cad")
    cad_data = embed_split("imdb_cad", "cad_pairs")
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr
    score = bundle.rating.predict(cad_data["h"])
    y = cad_data["y"]
    transfer = {
        "rating_spearman": float(spearmanr(score, y).statistic),
        "rating_auc": float(roc_auc_score(y, score)),
        "task_probe_auc_on_cad": float(roc_auc_score(y, bundle.task.proba(cad_data["h"])[:, 1])),
    }

    def get(summary, key):
        return summary.get(key, {})

    out = {
        "cebab": {
            "n": cebab["n_pairs"],
            "kernel_frac": cebab["overall"]["task_kernel_frac"],
            "kernel_frac_aspect": cebab["overall"]["task_kernel_frac_aspect"],
            "norm_vis_frac": cebab["overall"]["norm_vis_frac"],
            "spearman_task_human": cebab["overall"]["spearman_task_human"],
            "by_typology": {g["group"]: {
                "n": g["n"],
                "task_kernel_frac": g["task_kernel_frac"],
                "task_kernel_frac_aspect": g["task_kernel_frac_aspect"],
            } for g in cebab["by_typology"]},
        },
        "imdb_cad": {
            "n": cad["n_pairs"],
            "kernel_frac": cad["overall"]["task_kernel_frac"],
            "norm_vis_frac": cad["overall"]["norm_vis_frac"],
            "spearman_task_human": cad["overall"]["spearman_task_human"],
            "transfer": transfer,
            "tagged": cad["tagged"],
        },
        "replication": {
            "kernel_frac_abs_diff": abs(cad["overall"]["task_kernel_frac"]["mean"]
                                        - cebab["overall"]["task_kernel_frac"]["mean"]),
            "both_above_chance": (cad["overall"]["task_kernel_frac"]["mean"] > 0.1
                                  and cebab["overall"]["task_kernel_frac"]["mean"] > 0.1),
        },
    }
    write_json(RESULTS / "e6_summary.json", out)
    return out


# --------------------------------------------------------------------------- #
# E4 -- scalar intensity ladders
# --------------------------------------------------------------------------- #

E4_LADDERS = {
    ("food", "neg"): ["bad", "poor", "mediocre", "awful", "terrible", "disgusting"],
    ("food", "pos"): ["okay", "good", "great", "excellent", "amazing", "perfect"],
    ("service", "neg"): ["slow", "poor", "rude", "awful", "terrible"],
    ("service", "pos"): ["okay", "good", "great", "excellent", "outstanding"],
    ("ambiance", "neg"): ["dull", "plain", "cramped", "unpleasant", "awful"],
    ("ambiance", "pos"): ["okay", "pleasant", "nice", "beautiful", "stunning"],
    ("noise", "neg"): ["noticeable", "loud", "very loud", "deafening"],
    ("noise", "pos"): ["quiet", "peaceful", "silent"],
}

E4_TEMPLATES = {
    "food": ["The food was {w}.", "Overall, the food was {w}."],
    "service": ["The service was {w}.", "Overall, the service was {w}."],
    "ambiance": ["The ambiance was {w}.", "Overall, the ambiance was {w}."],
    "noise": ["The restaurant was {w}.", "Overall, the restaurant was {w}."],
}


def run_e4() -> dict:
    bundle = build_probes("cebab")
    rows = []
    texts = []
    for (aspect, polarity), ladder in E4_LADDERS.items():
        for ti, template in enumerate(E4_TEMPLATES[aspect]):
            for rank, word in enumerate(ladder):
                texts.append(template.format(w=word))
    unique = list(dict.fromkeys(texts))
    index = {t: i for i, t in enumerate(unique)}
    H = embed_extra("e4_ladders", unique).astype(np.float64)

    for (aspect, polarity), ladder in E4_LADDERS.items():
        for ti, template in enumerate(E4_TEMPLATES[aspect]):
            anchor_text = template.format(w=ladder[0])
            h0 = H[index[anchor_text]]
            for rank, word in enumerate(ladder):
                text = template.format(w=word)
                h1 = H[index[text]]
                m = decompose_offset(h0, h1, bundle, aspect)
                if not m:
                    continue
                # Absolute probe/task scores, not just changes from the anchor.
                pos, neg = aspect_indices(bundle.names, aspect)
                p = bundle.concept.probs(h1[None, :])[0]
                rows.append({
                    "aspect": aspect, "polarity": polarity, "template_id": ti,
                    "rank": rank, "word": word, "text": text,
                    "probe_score": float(bundle.concept.logits(h1[None, :])[0, pos]
                                         - bundle.concept.logits(h1[None, :])[0, neg]),
                    "probe_prob_score": float(p[pos] - p[neg]),
                    "task_score": float(bundle.rating.predict(h1[None, :])[0]),
                    "offset_norm": m["d_norm"],
                    "vis_norm": m["d_vis_norm"],
                    "ker_norm": m["d_ker_norm"],
                    "probe_delta_aspect": m.get("probe_delta_aspect"),
                    "task_delta_exact": m["task_delta_exact"],
                    "task_kernel_frac": m["task_kernel_frac"],
                })

    summary = []
    for (aspect, polarity), ladder in E4_LADDERS.items():
        for ti in range(len(E4_TEMPLATES[aspect])):
            rs = sorted([r for r in rows if r["aspect"] == aspect and r["polarity"] == polarity
                         and r["template_id"] == ti], key=lambda r: r["rank"])
            if len(rs) < 3:
                continue
            ranks = [r["rank"] for r in rs]
            summary.append({
                "aspect": aspect, "polarity": polarity, "template_id": ti, "n": len(rs),
                "words": [r["word"] for r in rs],
                "rho_probe_score": safe_spearman(ranks, [r["probe_score"] for r in rs]),
                "rho_task_score": safe_spearman(ranks, [r["task_score"] for r in rs]),
                "rho_offset_norm": safe_spearman(ranks, [r["offset_norm"] for r in rs]),
                "rho_ker_norm": safe_spearman(ranks, [r["ker_norm"] for r in rs]),
                "rho_probe_delta": safe_spearman(ranks, [r["probe_delta_aspect"] for r in rs]),
                "rho_task_delta": safe_spearman(ranks, [r["task_delta_exact"] for r in rs]),
            })
    write_csv(RESULTS / "e4_ladders.csv", rows)
    write_json(RESULTS / "e4_summary.json", {"per_ladder": summary})
    return {"rows": len(rows), "per_ladder": summary}


# --------------------------------------------------------------------------- #
# E8 -- static vs contextual prediction of the edit's task effect
# --------------------------------------------------------------------------- #

def run_e8() -> dict:
    """Static (per-lexical-pair mean) vs context-specific probe-visible prediction.

    The static predictor is the leave-one-context-out mean task effect of the
    same lexical substitution.  The contextual predictor is ``task_vis``, the
    part of the task effect that the concept probe can see in this particular
    carrier sentence.  The gap is the kernel/context part.
    """
    import pandas as pd
    df = pd.read_csv(RESULTS / "e2_contexts_cebab.csv")
    metrics = {}
    for kind in ["antonym", "synonym", "all"]:
        d = df if kind == "all" else df[df["kind"] == kind]
        per_pair = []
        for pair, g in d.groupby("pair"):
            y = g["task_delta_exact"].to_numpy(float)
            if len(y) < 5:
                continue
            # static LOO mean
            pred_static = (y.sum() - y) / (len(y) - 1)
            pred_ctx = g["task_vis"].to_numpy(float)
            sst = float(((y - y.mean()) ** 2).sum())
            per_pair.append({
                "pair": pair,
                "n": len(y),
                "mae_static": float(np.mean(np.abs(y - pred_static))),
                "mae_ctx": float(np.mean(np.abs(y - pred_ctx))),
                "r2_static": float(1 - ((y - pred_static) ** 2).sum() / sst) if sst > 0 else float("nan"),
                "r2_ctx": float(1 - ((y - pred_ctx) ** 2).sum() / sst) if sst > 0 else float("nan"),
                "within_r2_ctx": float(1 - ((y - pred_ctx) ** 2).sum() / sst) if sst > 0 else float("nan"),
                "within_sd_resid": float(np.std(y - pred_ctx, ddof=1)),
                "within_sd_task": float(np.std(y, ddof=1)),
            })
        metrics[kind] = per_pair

    def agg(per_pair, key):
        vals = [p[key] for p in per_pair if np.isfinite(p[key])]
        return _mean_ci(vals)

    out = {}
    for kind, pp in metrics.items():
        out[kind] = {
            "n_pairs": len(pp),
            "mae_static": agg(pp, "mae_static"),
            "mae_ctx": agg(pp, "mae_ctx"),
            "r2_static": agg(pp, "r2_static"),
            "r2_ctx": agg(pp, "r2_ctx"),
            "within_r2_ctx": agg(pp, "within_r2_ctx"),
            "within_sd_resid": agg(pp, "within_sd_resid"),
            "within_sd_task": agg(pp, "within_sd_task"),
            "per_pair": pp,
        }
    write_json(RESULTS / "e8_summary.json", out)
    return out


# --------------------------------------------------------------------------- #
# E7 -- token-level edited span vs pooled sentence
# --------------------------------------------------------------------------- #

def run_e7(n_pairs: int = 200, seed: int = 0) -> dict:
    """Sanity check: is the offset an artefact of mean pooling?

    For replacement edits, compare the offset at the edited span (mean of the
    token states inside the changed span) with the mean-pooled sentence offset.
    We do not train a separate span probe; the sentence probe is applied to the
    span offset as a directional check.
    """
    from .embed import encode_token_states
    bundle = build_probes("cebab")
    pairs = [p for p in load_cebab_pairs(["test"])
             if p.structure in {"substitute_word", "substitute_phrase"} and p.n_ops == 1]
    rng = np.random.default_rng(seed)
    if len(pairs) > n_pairs:
        idx = rng.permutation(len(pairs))[:n_pairs]
        pairs = [pairs[i] for i in idx]

    texts = []
    for p in pairs:
        texts += [p.original_text, p.edited_text]
    states = encode_token_states(texts, batch_size=16)
    rows = []
    for i, p in enumerate(pairs):
        orig, edit = states[2 * i], states[2 * i + 1]
        ops = [o for o in diff_texts(p.original_text, p.edited_text) if o.tag == "replace"]
        if not ops:
            continue
        op = max(ops, key=lambda o: (o.old_span[1] - o.old_span[0]) + (o.new_span[1] - o.new_span[0]))
        def span_mean(st, span):
            sel = [j for j, (s, e) in enumerate(st["offsets"])
                   if s < span[1] and e > span[0]]
            if not sel:
                return None
            return st["states"][sel].mean(0)
        so = span_mean(orig, op.old_span)
        se = span_mean(edit, op.new_span)
        if so is None or se is None:
            continue
        d_span = se.astype(np.float64) - so.astype(np.float64)
        h0 = orig["pooled"].astype(np.float64)
        h1 = edit["pooled"].astype(np.float64)
        d_sent = h1 - h0
        m = decompose_offset(h0, h1, bundle, p.aspect)
        if not m:
            continue
        # Apply the sentence probe/task direction to the span offset.
        dprobe_span = bundle.concept.coef.astype(np.float64) @ d_span
        dker_span = d_span - d_span @ bundle.P.T
        u = bundle.rating.coef.astype(np.float64) if bundle.rating is not None else np.zeros(d_span.shape)
        rows.append({
            "key": p.key, "aspect": p.aspect, "typology": p.typology,
            "cos_span_sent": cosine(d_span, d_sent),
            "norm_span": float(np.linalg.norm(d_span)),
            "norm_sent": float(np.linalg.norm(d_sent)),
            "norm_ratio": float(np.linalg.norm(d_span) / max(np.linalg.norm(d_sent), 1e-12)),
            "probe_delta_span": float(np.linalg.norm(dprobe_span)),
            "probe_delta_sent": float(np.linalg.norm(bundle.concept.coef.astype(np.float64) @ d_sent)),
            "task_ker_span": float(np.dot(u, dker_span)),
            "task_ker_sent": m["task_ker"],
            "task_kernel_frac_span": float(abs(np.dot(u, dker_span))
                                           / max(abs(np.dot(u, d_span)), 1e-12)),
            "task_kernel_frac_sent": m["task_kernel_frac"],
        })
    write_csv(RESULTS / "e7_span_vs_sentence.csv", rows)
    summary = {
        "n": len(rows),
        "cos_span_sent": _mean_ci([r["cos_span_sent"] for r in rows]),
        "norm_ratio": _mean_ci([r["norm_ratio"] for r in rows]),
        "frac_cos_above_0.5": float(np.mean([r["cos_span_sent"] > 0.5 for r in rows])) if rows else float("nan"),
        "task_kernel_frac_span": _mean_ci([r["task_kernel_frac_span"] for r in rows]),
        "task_kernel_frac_sent": _mean_ci([r["task_kernel_frac_sent"] for r in rows]),
    }
    write_json(RESULTS / "e7_summary.json", summary)
    return summary
