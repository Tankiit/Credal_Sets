"""Frozen-encoder sentence representations and on-disk caches.

The representation used throughout is the mean-pooled last hidden state of
``all-mpnet-base-v2`` (the encoder used by the existing concept models), at
``max_length=384``.  The model is loaded from a local snapshot so that the
sandbox does not need to write to the HuggingFace cache.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from .common import CACHE, DATA, ROOT, load_jsonl, log

DEFAULT_ENCODER = os.environ.get("LEXICAL_ENCODER", str(ROOT / ".hf" / "models" / "mpnet"))

_MODEL = None
_TOKENIZER = None
_DEVICE = None


def _device() -> str:
    global _DEVICE
    if _DEVICE is not None:
        return _DEVICE
    if torch.cuda.is_available():
        _DEVICE = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        _DEVICE = "mps"
    else:
        _DEVICE = "cpu"
    return _DEVICE


def _load(encoder: str = DEFAULT_ENCODER):
    global _MODEL, _TOKENIZER
    if _MODEL is None:
        log(f"  loading encoder {encoder} on {_device()}")
        _TOKENIZER = AutoTokenizer.from_pretrained(encoder)
        _MODEL = AutoModel.from_pretrained(encoder).to(_device()).eval()
    return _TOKENIZER, _MODEL


@torch.no_grad()
def encode_texts(texts: list[str], batch_size: int = 96, max_length: int = 384,
                 encoder: str = DEFAULT_ENCODER, show_progress: bool = True) -> np.ndarray:
    tokenizer, model = _load(encoder)
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="  embedding", leave=False)
    for start in iterator:
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_length,
                          padding=True, return_tensors="pt").to(_device())
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = ((hidden * mask).sum(1) / mask.sum(1)).float().cpu().numpy()
        out[idx] = pooled
    return out


@torch.no_grad()
def encode_token_states(texts: list[str], batch_size: int = 32, max_length: int = 384,
                        encoder: str = DEFAULT_ENCODER) -> list[dict]:
    """Token-level last hidden states, with character offsets.

    Returns one dict per text: ``tokens`` (list[str]), ``offsets`` (list[(s,e)]),
    ``states`` (n_tokens, d) and ``pooled`` (d,).  ``offset_mapping`` comes from
    the fast tokenizer, so span alignment uses character positions.
    """
    tokenizer, model = _load(encoder)
    results: list[dict] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        batch = tokenizer(chunk, truncation=True, max_length=max_length, padding=True,
                          return_tensors="pt", return_offsets_mapping=True)
        offsets = batch.pop("offset_mapping").cpu().tolist()
        batch = batch.to(_device())
        hidden = model(**batch).last_hidden_state.cpu().numpy()
        mask = batch["attention_mask"].cpu().numpy()
        for row, text in enumerate(chunk):
            n = int(mask[row].sum())
            # Fast tokenizers include special tokens; offsets for them are (0, 0).
            offs = offsets[row][:n]
            keep = [i for i, (s, e) in enumerate(offs) if e > s]
            states = hidden[row][keep]
            offs = [offs[i] for i in keep]
            results.append({
                "text": text,
                "tokens": [text[s:e] for s, e in offs],
                "offsets": offs,
                "states": states,
                "pooled": states.mean(0) if len(states) else np.zeros(hidden.shape[-1], np.float32),
            })
    return results


def _hash_texts(texts: list[str]) -> str:
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:20]


def embed_extra(key: str, texts: list[str], batch_size: int = 96) -> np.ndarray:
    """Embed arbitrary texts, cached by content hash under the given key."""
    digest = _hash_texts(texts)
    path = CACHE / "extra" / f"{key}-{digest}.npy"
    if path.exists():
        return np.load(path)
    arr = encode_texts(texts, batch_size=batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


def load_split(dataset: str, split: str) -> list[dict]:
    return load_jsonl(DATA / dataset / f"{split}.jsonl")


def embed_split(dataset: str, split: str, batch_size: int = 96) -> dict:
    """Return aligned ``h`` (n,d), ``y`` (n,), ``C`` (n,k) or None, and texts."""
    path = CACHE / dataset / f"{split}.npz"
    meta_path = CACHE / dataset / f"{split}.json"
    if path.exists() and meta_path.exists():
        z = np.load(path)
        meta = json.loads(meta_path.read_text())
        return {"h": z["h"], "y": z["y"], "C": z["C"] if "C" in z else None,
                "texts": meta["texts"], "rows": meta["rows"]}

    rows = load_split(dataset, split)
    texts = [r["text"] for r in rows]
    log(f"  embedding {dataset}/{split}: {len(texts)} texts")
    h = encode_texts(texts, batch_size=batch_size)
    y = np.asarray([r["label"] for r in rows], dtype=np.int64)
    has_c = all(r.get("concepts") is not None for r in rows)
    C = np.asarray([r["concepts"] for r in rows], dtype=np.float32) if has_c else None
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, h=h, y=y, **({"C": C} if C is not None else {}))
    meta_path.write_text(json.dumps({"texts": texts, "rows": rows}, default=str))
    return {"h": h, "y": y, "C": C, "texts": texts, "rows": rows}
