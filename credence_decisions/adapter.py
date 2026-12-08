"""Convert CREDENCE tensors, or equivalent NumPy arrays, into decision inputs."""

import numpy as np

from .records import Concept


def as_array(values):
    if hasattr(values, "detach"):
        return values.detach().cpu().float().numpy()
    return np.asarray(values, dtype=float)


def decision_inputs(outputs, weights, names):
    """Yield confidence and concept profiles for a batch of classifier outputs."""
    logits = as_array(outputs["logits"])
    weights = as_array(weights)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("Decision inputs require multiclass logits (including binary softmax)")
    if len(set(names)) != len(names) or weights.shape != (logits.shape[1], len(names)):
        raise ValueError("Concept names must match the linear task classifier")
    signals = {
        key: as_array(outputs[key])
        for key in ("disagreement", "ambiguity", "credal_lower", "credal_upper")
    }
    if any(array.shape != (len(logits), len(names)) for array in signals.values()):
        raise ValueError("CREDENCE concept outputs must have shape [batch, concepts]")
    top = np.argsort(-logits, axis=1, kind="stable")[:, :2]
    # Absolute leading-margin movement per unit change in the concept.
    sensitivity = np.abs(weights[top[:, 0]] - weights[top[:, 1]])
    confidence = 1 / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)
    for row in range(len(logits)):
        concepts = {
            name: Concept(
                eu=float(signals["disagreement"][row, index]),
                au=float(signals["ambiguity"][row, index]),
                lower=float(signals["credal_lower"][row, index]),
                upper=float(signals["credal_upper"][row, index]),
                sensitivity=float(sensitivity[row, index]),
            )
            for index, name in enumerate(names)
        }
        yield float(confidence[row]), concepts
