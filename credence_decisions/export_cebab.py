"""Export single-judgment CEBaB interventions from an encoder CREDENCE checkpoint."""

import argparse
import ast
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

import numpy as np

from .adapter import as_array, decision_inputs
from .records import Case, write_cases


def worker_labels(value):
    if not value:
        return {}
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if not isinstance(value, Mapping):
        raise ValueError("Expected CEBaB worker labels as a mapping")
    return value


def star_class(star, label_type):
    rating = int(star)
    if not 1 <= rating <= 5:
        raise ValueError(f"Invalid CEBaB rating {rating}")
    if label_type == "binary":
        return int(rating >= 3)
    if label_type == "ternary":
        return int(rating >= 3) + int(rating >= 4)
    return rating - 1


def review_losses(row, logits, concept_probs, weights, bias, names, label_type):
    """Replay one uniformly drawn aspect vote against disjoint rating workers."""
    rating_workers = worker_labels(row["review_workers"])
    if not rating_workers:
        return None
    ratings = np.array([star_class(value, label_type) for value in rating_workers.values()])
    original = int(np.argmax(logits))
    baseline = float(np.mean(ratings != original))
    losses = {"predict": baseline}
    replacements = {"Negative": 0.0, "Positive": 1.0}

    def checked_loss(index, vote):
        if vote not in replacements:
            return baseline
        updated = concept_probs.copy()
        updated[index] = replacements[vote]
        predicted = int(np.argmax(np.clip(weights @ updated + bias, -15, 15)))
        return float(np.mean(ratings != predicted))

    for index, name in enumerate(names):
        workers = worker_labels(row[f"{name}_aspect_validation_workers"])
        votes = [vote for worker, vote in workers.items() if worker not in rating_workers]
        losses[f"verify:{name}"] = mean(checked_loss(index, vote) for vote in votes) if votes else baseline
    return losses


def export(checkpoint_path, output_path, batch_size, limit):
    import torch
    from datasets import load_dataset

    from credence import CREDENCE, ExperimentConfig, get_hidden_states, load_model
    from dataloader import DATASET_INFO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ExperimentConfig(**checkpoint["config"])
    if config.dataset != "cebab" or config.get_model_type() != "encoder" or not config.freeze_encoder:
        raise ValueError("Use a CEBaB CREDENCE checkpoint trained with a frozen encoder")
    metadata = checkpoint["metadata"]
    names = metadata["concept_names"]
    encoder, tokenizer, dimension, model_type = load_model(config, device)
    model = CREDENCE(
        input_dim=dimension, num_concepts=metadata["num_concepts"],
        num_classes=metadata["num_classes"], head_configs=config.get_head_configs(),
        aleatoric_mode=config.aleatoric_mode, model_type=model_type,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    encoder.eval()
    weights, bias = as_array(model.classifier.W), as_array(model.classifier.b)
    info = DATASET_INFO["cebab"]
    dataset = load_dataset(info["hf_path"], split=info["test_split"])
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    cases = []
    with torch.inference_mode():
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start + batch_size]
            encoding = tokenizer(
                batch["description"], padding="max_length", truncation=True,
                max_length=config.max_length, return_tensors="pt",
            )
            ids = encoding["input_ids"].to(device)
            mask = encoding["attention_mask"].to(device)
            outputs = model(get_hidden_states(encoder, ids, mask, model_type), mask)
            logits = as_array(outputs["logits"])
            probabilities = as_array(outputs["concept_probs"])
            for index, (confidence, concepts) in enumerate(decision_inputs(outputs, weights, names)):
                row = {key: values[index] for key, values in batch.items()}
                losses = review_losses(row, logits[index], probabilities[index], weights, bias,
                                       names, config.label_type)
                if losses is not None:
                    cases.append(Case(str(row["id"]), str(row["original_id"]), confidence,
                                      concepts, losses))
    if not cases:
        raise ValueError("No usable CEBaB intervention records")
    write_cases(output_path, cases)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Limit dataset rows for a quick check")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    try:
        count = export(args.checkpoint, args.output, args.batch_size, args.limit)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(f"Wrote {count} CEBaB intervention records to {args.output}")


if __name__ == "__main__":
    main()
