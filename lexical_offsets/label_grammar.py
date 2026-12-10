"""Label the 140-row E2 grammar audit sheet.

This is an *LLM audit*, not a human annotation.  The rules are explicit so a
human can re-check the flagged rows quickly.
"""

from __future__ import annotations

import re
from collections import Counter

import pandas as pd

from .common import RESULTS, SEED_NEG, SEED_POS, TOKEN_RE, write_csv
from .context_features import _clause_start, _sentence_bounds, _tokens, extract


def _polarity(word: str) -> int:
    if word in SEED_POS:
        return 1
    if word in SEED_NEG:
        return -1
    return 0


def label_row(row: pd.Series) -> dict:
    source, target = row["pair"].split("->")
    text = row["original"]
    edited = row["transplanted"]
    f = extract(text, source)
    toks = _tokens(text)
    lower = [t[0].lower() for t in toks]
    hit = [i for i, w in enumerate(lower) if w == source]
    adj = hit[0] if hit else None
    target_pol = _polarity(target)

    grammar = "yes"
    note = []
    if target.lower() not in edited.lower():
        grammar = "no"
        note.append("target missing")
    if adj is None:
        grammar = "uncertain"
        note.append("source not found")

    # Local coordination contradiction: only flag an opposite-polarity word
    # within +/-2 tokens (e.g. "disgusting and imaginative").  A mixed review
    # such as "terrible food, charming atmosphere" is coherent across aspects.
    contradiction = False
    if adj is not None and target_pol != 0:
        window = lower[max(0, adj - 2):adj + 3]
        others = [w for w in window if _polarity(w) == -target_pol and w != source]
        if others:
            contradiction = True
            note.append("opposite-polarity word adjacent to target")

    meaning = "yes"
    if f.get("in_negation_scope"):
        meaning = "no"
        note.append("source in negation scope: target reverses intended polarity")
    elif contradiction:
        meaning = "uncertain"
    elif f.get("irrealis_modal"):
        meaning = "yes"
        note.append("irrealis/modal carrier; target still in hypothetical")

    if grammar == "yes" and not note:
        note.append("adjectival slot; no obvious conflict")
    return {
        **row.to_dict(),
        "acceptable_grammar": grammar,
        "same_meaning_as_intended": meaning,
        "notes": "; ".join(note),
        "label_source": "LLM audit (not human)",
    }


def main() -> dict:
    df = pd.read_csv(RESULTS / "e2_grammar_sample.csv")
    out = pd.DataFrame([label_row(r) for _, r in df.iterrows()])
    write_csv(RESULTS / "e2_grammar_sample.csv", out.to_dict("records"))
    summary = {
        "n": len(out),
        "grammar": dict(Counter(out["acceptable_grammar"])),
        "meaning": dict(Counter(out["same_meaning_as_intended"])),
        "flagged": out[(out["acceptable_grammar"] != "yes")
                       | (out["same_meaning_as_intended"] != "yes")][
            ["pair", "original", "transplanted", "acceptable_grammar",
             "same_meaning_as_intended", "notes"]].to_dict("records"),
    }
    (RESULTS / "e2_grammar_summary.json").write_text(
        __import__("json").dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    s = main()
    print(s["grammar"], s["meaning"], "flagged", len(s["flagged"]))
