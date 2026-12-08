"""Score paired lexical edits through the native residual logit CBM and its exact twins."""

import argparse
from pathlib import Path
import torch

from concept_datasets import load_meta
from concept_models.features import embed_texts
from concept_models.models import CBM, load_model
from concept_models.reparam import invisible_map, make_twin
from .items import read_jsonl, write_jsonl


def rating(logits):
    stars = torch.arange(1, logits.shape[1] + 1, dtype=torch.float64)
    return logits.double().softmax(-1) @ stars


def endpoint_polarities(items):
    """Per-endpoint overwrite polarities.

    Constructed pairs share one intended polarity (pilot.csv convention).
    Natural edits carry each CEBaB record's own annotation as polarity_a /
    polarity_b, so a polarity reversal keeps a nonzero median contrast.
    """
    a, b = [], []
    for r in items:
        has_a, has_b = "polarity_a" in r, "polarity_b" in r
        if has_a != has_b:
            raise ValueError(
                f"Item {r.get('item_id', '?')}: specify both or neither of "
                "polarity_a/polarity_b"
            )
        a.append(r["polarity_a"] if has_a else r["polarity"])
        b.append(r["polarity_b"] if has_b else r["polarity"])
    return a, b


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)


def masked_state(source, endpoint, mask):
    return torch.where(mask, endpoint, source)


def evaluate(model, xa, xb, target, other, labels):
    a, b = model(xa), model(xb)
    z, end = a["z"], b["z"]
    base = a["logits"]
    k = model.k
    all_aspects = torch.zeros_like(z, dtype=torch.bool)
    all_aspects[:, :k] = True
    pad = torch.zeros_like(z[:, k:], dtype=torch.bool)
    effects = {}
    deltas = {}
    for method, mask in (
        ("target", torch.cat([target, pad], 1)),
        ("other", torch.cat([other, pad], 1)),
        ("all_aspects", all_aspects),
        ("residual", ~all_aspects),
    ):
        logits = model.head(masked_state(z, end, mask))
        deltas[method] = logits - base
        effects[method] = rating(logits) - rating(base)
    # Compare each endpoint's own polarity overwrite on the very same source:
    # they coincide for constructed pairs and differ for natural reversals (a
    # single overwrite against base is a different estimand).
    ma = model(xa, labels[0], target)["logits"]
    mb = model(xa, labels[1], target)["logits"]
    effects["median"] = rating(mb) - rating(ma)
    close(deltas["all_aspects"] + deltas["residual"], b["logits"] - base)
    close(model.head(masked_state(z, z, all_aspects)), base)
    return a, b, effects


@torch.inference_mode()
def run(args):
    items = read_jsonl(args.items)
    texts = list(dict.fromkeys(r[key] for r in items for key in ("a", "b")))
    models = [(path, load_model(path / "model.pt")) for path in args.runs]
    if not models or not all(
        isinstance(m, CBM)
        and m.head_input == "logits"
        and m.r > 0
        and m.config["dataset"] == "cebab"
        and len(m.head) == 1
        for _, m in models
    ):
        raise ValueError("Expected CEBaB residual CBMs with a linear logit head")
    encoder = models[0][1].config["encoder"]
    if any(m.config["encoder"] != encoder for _, m in models):
        raise ValueError("Checkpoints require different feature encoders")
    if args.cache and args.cache.exists():
        cache = torch.load(args.cache, map_location="cpu", weights_only=True)
        if cache["texts"] != texts or cache["encoder"] != encoder:
            raise ValueError("Feature cache belongs to another encoder or manifest")
        X = cache["X"]
    else:
        X = embed_texts(texts, encoder, batch_size=args.batch_size)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(texts=texts, encoder=encoder, X=X), args.cache)
    if len(X) != len(texts):
        raise ValueError("Wrong number of cached embeddings")
    index = {t: i for i, t in enumerate(texts)}
    xa, xb = (X[[index[r[key]] for r in items]] for key in ("a", "b"))
    names = load_meta("cebab")["concept_names"]

    def cols(aspects, suffix):
        return torch.tensor([names.index(f"{a}_{suffix}") for a in aspects])

    aspects = [r["aspect"] for r in items]
    pos, neg = cols(aspects, "pos"), cols(aspects, "neg")
    idx = torch.arange(len(items))
    target = torch.zeros((len(items), len(names)), dtype=torch.bool)
    other = torch.zeros_like(target)
    target[idx, pos] = target[idx, neg] = True
    alt = ["service" if a == "food" else "food" for a in aspects]
    other[idx, cols(alt, "pos")] = other[idx, cols(alt, "neg")] = True

    def bits(polarities):
        y = torch.zeros_like(target, dtype=torch.float)
        y[idx, [names.index(f"{r['aspect']}_{p}") for r, p in zip(items, polarities)]] = 1.0
        return y

    polarities_a, polarities_b = endpoint_polarities(items)
    labels = bits(polarities_a), bits(polarities_b)
    rows = []
    for path, model in models:
        a, b, base = evaluate(model, xa, xb, target, other, labels)
        delta = b["concept_logits"] - a["concept_logits"]
        full = rating(b["logits"]) - rating(a["logits"])
        for seed in args.seeds:
            for mix in args.mix:
                twin, _ = make_twin(
                    model, rotate=args.rotate, mix=mix, shift=0.0, seed=seed
                )
                ta, tb, effects = evaluate(twin, xa, xb, target, other, labels)
                for before, after in ((a, ta), (b, tb)):
                    for key in ("logits", "concept_logits"):
                        close(before[key], after[key])
                if mix == 0:
                    for m in base:
                        close(effects[m], base[m])
                # Recover the exact CBM map used by make_twin (one readout block).
                _, R = model.readout_blocks()[0]
                B, _, _ = invisible_map(
                    R,
                    rotate=args.rotate,
                    mix=mix,
                    shift=0.0,
                    generator=torch.Generator().manual_seed(seed),
                )
                change = torch.zeros_like(a["z"])
                change[:, : model.k] = torch.where(target, delta, 0.0)
                corrected = twin.head(ta["z"] + change @ B.float().T)
                close(corrected, model.head(a["z"] + change))
                for i, item in enumerate(items):
                    common = {
                        k: item[k]
                        for k in (
                            "item_id",
                            "fingerprint",
                            "source_id",
                            "family",
                            "aspect",
                        )
                    }
                    rows.append(
                        dict(
                            common,
                            run=path.name,
                            mix=mix,
                            twin_seed=seed,
                            rotate=args.rotate,
                            full=float(full[i]),
                            aspect_score=float(delta[i, pos[i]] - delta[i, neg[i]]),
                            delta_pos=float(delta[i, pos[i]]),
                            delta_neg=float(delta[i, neg[i]]),
                            base={k: float(v[i]) for k, v in base.items()},
                            twin={k: float(v[i]) for k, v in effects.items()},
                        )
                    )
    write_jsonl(args.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items")
    p.add_argument("out")
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--mix", nargs="+", type=float, default=[0, 1])
    p.add_argument("--rotate", type=float, default=1.0)
    p.add_argument("--cache", type=Path)
    p.add_argument("--batch-size", type=int, default=32)
    run(p.parse_args())
