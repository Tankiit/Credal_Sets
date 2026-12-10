"""Surface features for the E9 lexical-context regression.

These are deliberately transparent heuristics, not a parser.  They are meant to
be auditable and replaceable: every feature is a function of the carrier text
and the position of the substituted adjective.
"""

from __future__ import annotations

from dataclasses import dataclass

from .common import INTENSIFIERS, NEGATORS, SEED_NEG, SEED_POS, TOKEN_RE

CONTRAST = {"but", "although", "though", "however", "yet", "while", "whereas",
            "despite", "nevertheless", "nonetheless", "conversely"}
MODALS = {"would", "could", "should", "might", "may", "must"}
CONDITIONAL = {"if", "unless", "whether"}
PUNCT_BOUND = {".", "!", "?", ";", ":", ","}

HEAD_GROUPS = {
    "food": {"food", "meal", "dish", "dishes", "appetizer", "appetizers", "entree",
             "entrees", "pasta", "pizza", "steak", "sushi", "dessert", "desserts",
             "menu", "wine", "cocktail", "cocktails", "cuisine", "flavor", "flavour",
             "taste", "seasoning", "ingredients", "portion", "portions", "sauce",
             "salad", "soup", "bread", "cheese", "fish", "chicken", "beef", "lamb"},
    "service": {"service", "staff", "waiter", "waiters", "waitress", "waitresses",
                "server", "servers", "host", "hostess", "manager", "bartender",
                "employees", "team"},
    "ambiance": {"ambiance", "ambience", "atmosphere", "decor", "decoration",
                 "lighting", "room", "interior", "setting", "vibe", "environment",
                 "seating"},
    "noise": {"noise", "volume", "sound", "music"},
    "experience": {"time", "experience", "night", "evening", "lunch", "dinner",
                   "brunch", "visit", "place", "location", "view", "date",
                   "occasion", "restaurant"},
}
HEAD_LOOKUP = {}
for _g, _ws in HEAD_GROUPS.items():
    for _w in _ws:
        HEAD_LOOKUP.setdefault(_w, _g)
HEAD_NOUNS = set(HEAD_LOOKUP)


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in TOKEN_RE.finditer(text)]


def _sentence_bounds(tokens, adj_idx):
    start = 0
    for i in range(adj_idx - 1, -1, -1):
        if tokens[i][0] in {".", "!", "?"}:
            start = i + 1
            break
    end = len(tokens)
    for i in range(adj_idx + 1, len(tokens)):
        if tokens[i][0] in {".", "!", "?"}:
            end = i + 1
            break
    return start, end


def _clause_start(tokens, adj_idx, sent_start):
    start = sent_start
    for i in range(adj_idx - 1, sent_start - 1, -1):
        w = tokens[i][0].lower()
        if w in {",", ";", ":"} or w in CONTRAST:
            start = i + 1
            break
    return start


def _nearest_noun(tokens, adj_idx):
    # Right-first: "good food"; fall back to the subject: "the food was good".
    for j in range(adj_idx + 1, min(len(tokens), adj_idx + 3)):
        w = tokens[j][0].lower()
        if w in HEAD_NOUNS:
            return w
    for j in range(adj_idx - 1, max(-1, adj_idx - 7), -1):
        w = tokens[j][0].lower()
        if w in HEAD_NOUNS:
            return w
    return ""


def extract(text: str, source: str) -> dict:
    """Return lexical-context features for one carrier and its source adjective."""
    toks = _tokens(text)
    lower = [t[0].lower() for t in toks]
    hits = [i for i, w in enumerate(lower) if w == source]
    if not hits:
        return {}
    # The E2 miner required exactly one occurrence; keep the first if a rare
    # duplicate slipped through.
    adj = hits[0]
    sent_start, sent_end = _sentence_bounds(toks, adj)
    clause_start = _clause_start(toks, adj, sent_start)
    sent_words = lower[sent_start:sent_end]

    # Negation scope: same clause, up to six tokens before the adjective.
    scope = lower[max(clause_start, adj - 6):adj]
    in_neg = any(w in NEGATORS for w in scope)

    # Contrast: sentence-level primary; also record whether the marker precedes
    # the adjective in the sentence.
    contrast_sent = any(w in CONTRAST for w in sent_words)
    contrast_before = any(w in CONTRAST for w in lower[sent_start:adj])

    # Irrealis / modal: modal in the clause window, or a conditional in the
    # sentence.  Split into two features so their effects are separable.
    modal_window = lower[max(clause_start, adj - 8):adj]
    modal_nearby = any(w in MODALS for w in modal_window)
    conditional = any(w in CONDITIONAL for w in sent_words)

    # Intensifier immediately before the adjective.
    intens = any(w in INTENSIFIERS for w in lower[max(0, adj - 2):adj])

    head = _nearest_noun(toks, adj)
    head_group = HEAD_LOOKUP.get(head, "other")
    source_pos = int(source in SEED_POS)
    if source in SEED_NEG:
        source_pos = 0

    return {
        "n_tokens": len(toks),
        "inv_length": 1.0 / max(len(toks), 1),
        "log_length": float(__import__("math").log1p(len(toks))),
        "in_negation_scope": int(in_neg),
        "under_contrast": int(contrast_sent),
        "contrast_before": int(contrast_before),
        "irrealis_modal": int(modal_nearby or conditional),
        "modal_nearby": int(modal_nearby),
        "conditional": int(conditional),
        "intensifier_nearby": int(intens),
        "head_noun": head,
        "head_noun_group": head_group,
        "head_noun_specific": head if head else "other",
        "source_pos": source_pos,
        "neg_x_pos": int(in_neg) * source_pos,
        "contrast_x_pos": int(contrast_sent) * source_pos,
        "irrealis_x_pos": int(modal_nearby or conditional) * source_pos,
        "intens_x_pos": int(intens) * source_pos,
    }


def feature_columns(df) -> tuple[list[str], list[str]]:
    """Return (numeric lexical features, one-hot head-noun columns)."""
    numeric = ["in_negation_scope", "under_contrast", "irrealis_modal",
               "intensifier_nearby"]
    heads = sorted(g for g in df["head_noun_group"].unique() if g != "other")
    head_cols = [f"head_{g}" for g in heads]
    return numeric, head_cols
