"""Automated acceptability audit for the 140 E2 transplants.

Three checks, no human labels required:
  1. round-trip: replacing the target with the source recovers the original;
  2. CoLA: a RoBERTa-base CoLA classifier scores the transplanted sentence;
  3. MLM plausibility: RoBERTa-base probability of the target vs the source in
     the same carrier.

The output is a *model-based audit*, not a human annotation.  It is meant to
replace the "human spot-check" requirement with a reproducible screen and a
small set of flagged rows that a human could inspect if desired.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForMaskedLM, AutoModelForSequenceClassification, AutoTokenizer

from .common import RESULTS, diff_texts, write_csv, write_json

DEVICE = "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
COLA = ".hf/models/cola"
MLM = "roberta-base"


def _pairs():
    df = pd.read_csv(RESULTS / "e2_grammar_sample.csv")
    out = []
    for _, r in df.iterrows():
        source, target = r["pair"].split("->")
        ops = [o for o in diff_texts(r["original"], r["transplanted"]) if o.tag == "replace"]
        if len(ops) != 1:
            out.append({**r.to_dict(), "source": source, "target": target,
                        "old_span": (0, 0), "new_span": (0, 0), "roundtrip_ok": False,
                        "note": "not a single replacement"})
            continue
        op = ops[0]
        source_surface = r["original"][op.old_span[0]:op.old_span[1]]
        roundtrip = (r["transplanted"][:op.new_span[0]] + source_surface
                     + r["transplanted"][op.new_span[1]:])
        out.append({**r.to_dict(), "source": source, "target": target,
                    "old_span": op.old_span, "new_span": op.new_span,
                    "roundtrip_ok": roundtrip.strip() == r["original"].strip(),
                    "note": ""})
    return out


@torch.no_grad()
def _cola_scores(texts, batch_size=32):
    tok = AutoTokenizer.from_pretrained(COLA)
    model = AutoModelForSequenceClassification.from_pretrained(COLA).to(DEVICE).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        b = tok(texts[i:i + batch_size], return_tensors="pt", truncation=True,
                max_length=256, padding=True).to(DEVICE)
        p = model(**b).logits.softmax(-1)[:, 1].cpu().numpy()
        out.extend(p.tolist())
    return out


def _overlap_tokens(offsets, span):
    return [j for j, (s, e) in enumerate(offsets) if s < span[1] and e > span[0]]


@torch.no_grad()
def _mlm_logp(items, batch_size=16):
    tok = AutoTokenizer.from_pretrained(MLM, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(MLM, local_files_only=True).to(DEVICE).eval()
    mask_id = tok.mask_token_id
    results = []
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        encoded = [tok(x["text"], return_offsets_mapping=True, truncation=True,
                       max_length=256) for x in chunk]
        maxlen = max(len(e["input_ids"]) for e in encoded)
        input_ids, attention, positions, target_ids = [], [], [], []
        for e, x in zip(encoded, chunk):
            ids = e["input_ids"]
            offs = e["offset_mapping"]
            pos = _overlap_tokens(offs, x["span"])
            if not pos:
                pos = [min(range(len(ids)), key=lambda j: abs(offs[j][0] - x["span"][0]))]
            ids = list(ids)
            tids = [ids[j] for j in pos]
            for j in pos:
                ids[j] = mask_id
            pad = maxlen - len(ids)
            input_ids.append(ids + [tok.pad_token_id] * pad)
            attention.append([1] * len(ids) + [0] * pad)
            positions.append(pos)
            target_ids.append(tids)
        input_ids = torch.tensor(input_ids, device=DEVICE)
        attention = torch.tensor(attention, device=DEVICE)
        logits = model(input_ids=input_ids, attention_mask=attention).logits
        logp = logits.log_softmax(-1)
        for row, pos, tids in zip(logp, positions, target_ids):
            results.append(float(sum(row[j, tid].item() for j, tid in zip(pos, tids))))
    return results


def run_audit() -> dict:
    rows = _pairs()
    texts_o = [r["original"] for r in rows]
    texts_t = [r["transplanted"] for r in rows]
    cola_o = _cola_scores(texts_o)
    cola_t = _cola_scores(texts_t)

    mlm_items = []
    for r in rows:
        mlm_items.append({"text": r["original"], "span": r["old_span"]})
        mlm_items.append({"text": r["transplanted"], "span": r["new_span"]})
    mlm = _mlm_logp(mlm_items)
    mlm_o = mlm[0::2]
    mlm_t = mlm[1::2]

    mlm_cut = float(np.quantile([mt - mo for mo, mt in zip(mlm_o, mlm_t)], 0.02))
    out = []
    for r, co, ct, mo, mt in zip(rows, cola_o, cola_t, mlm_o, mlm_t):
        delta_cola = ct - co
        delta_mlm = mt - mo
        flags = []
        if not r["roundtrip_ok"]:
            flags.append("roundtrip_fail")
        if delta_cola < -0.30:
            flags.append("cola_drop")
        if ct < 0.30:
            flags.append("cola_low")
        if delta_mlm < mlm_cut:
            flags.append("semantic_outlier")
        status = "fail" if "roundtrip_fail" in flags else (
            "warn" if ("cola_drop" in flags or "cola_low" in flags) else "pass")
        out.append({
            "pair": r["pair"], "kind": r["kind"],
            "original": r["original"], "transplanted": r["transplanted"],
            "roundtrip_ok": r["roundtrip_ok"],
            "cola_original": co, "cola_transplant": ct, "delta_cola": delta_cola,
            "mlm_logp_original": mo, "mlm_logp_transplant": mt, "delta_mlm": delta_mlm,
            "automated_status": status, "flags": ",".join(flags),
            "llm_grammar": r["acceptable_grammar"],
            "llm_meaning": r["same_meaning_as_intended"],
            "llm_notes": r["notes"],
        })
    df = pd.DataFrame(out)
    write_csv(RESULTS / "automated_audit.csv", df.to_dict("records"))

    summary = {
        "n": len(df),
        "status": dict(Counter(df["automated_status"])),
        "roundtrip_ok": int(df["roundtrip_ok"].sum()),
        "cola_transplant_median": float(df["cola_transplant"].median()),
        "cola_drop_median": float(df["delta_cola"].median()),
        "mlm_delta_median": float(df["delta_mlm"].median()),
        "flags": {k: int(v) for k, v in
                  Counter([f for flags in df["flags"] for f in flags.split(",") if f]).items()},
        "mlm_2pct_cut": mlm_cut,
        "flagged_rows": df[df["automated_status"] != "pass"][
            ["pair", "transplanted", "cola_transplant", "delta_cola", "delta_mlm",
             "automated_status", "flags", "llm_meaning"]].to_dict("records"),
    }
    write_json(RESULTS / "automated_audit_summary.json", summary)
    lines = ["# Automated acceptability audit", "",
             f"Rows: {len(df)}; checks: round-trip, CoLA, RoBERTa MLM target plausibility.", "",
             f"- round-trip pass: {summary['roundtrip_ok']}/{len(df)}",
             f"- status: {summary['status']}",
             f"- median CoLA P(acceptable), transplant: {summary['cola_transplant_median']:.3f}",
             f"- median CoLA change (transplant - original): {summary['cola_drop_median']:.3f}",
             f"- median MLM log-prob change: {summary['mlm_delta_median']:.3f}",
             f"- flags: {summary['flags']}", "",
             "| pair | status | CoLA | ΔCoLA | ΔMLM | flags |",
             "|---|---|---:|---:|---:|---|"]
    for _, r in df[df["automated_status"] != "pass"].iterrows():
        lines.append(f"| {r['pair']} | {r['automated_status']} | {r['cola_transplant']:.2f} | "
                     f"{r['delta_cola']:+.2f} | {r['delta_mlm']:+.2f} | {r['flags']} |")
    (RESULTS / "automated_audit_summary.md").write_text("\n".join(lines) + "\n")
    return summary


if __name__ == "__main__":
    s = run_audit()
    print(json.dumps({k: v for k, v in s.items() if k != "flagged_rows"}, indent=2))
