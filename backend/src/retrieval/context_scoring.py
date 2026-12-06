"""Fixed [0, 1] relevance scale and bounded exponential context pooling."""

import numpy as np

MISSING_CONTEXT_SCORE = 0.1
DEFAULT_CONTEXT_TEMPERATURE = 0.1
SCORING_PROFILE = "unit_cosine_softmax_context_v1"


def unit_scores(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Scores must be finite")
    return np.clip(values, 0.0, 1.0)


def normalized_weights(weights, count):
    values = np.asarray(weights if weights is not None else np.ones(count), dtype=float)
    if (
        values.shape != (count,)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or values.max(initial=0) <= 0
    ):
        raise ValueError("Weights must be finite, nonnegative and have positive sum")
    values = values / values.max()
    return values / values.sum()


def pool_context(scores, temperature=DEFAULT_CONTEXT_TEMPERATURE):
    """Softmax-weighted mean, not logsumexp; empty source contributes 0.1."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Context temperature must be finite and positive")
    scores = unit_scores(scores)
    if scores.ndim != 1:
        raise ValueError("Context pooling expects one score per segment")
    if not scores.size:
        return MISSING_CONTEXT_SCORE, []
    weights = np.exp((scores - scores.max()) / temperature)
    weights /= weights.sum()
    return float(weights @ scores), weights.tolist()
