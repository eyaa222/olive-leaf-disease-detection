"""From probabilities to a decision for the farmer."""
import numpy as np

ACTIONS = {
    0: "No visible sign of the 2 known diseases on this leaf. Check several other leaves of the tree.",
    1: "Signs of olive bud mite (Aculus olearius). Check the buds and other leaves, then ask a technician about treatment.",
    2: "Signs of peacock spot (fungus). Check the rest of the tree, then ask a technician about treatment.",
}
UNSURE = "The model is not sure. Take another photo or ask an agricultural expert."


def choose_threshold(p_val, y_val, target=0.95):
    """Smallest confidence for which the accepted VALIDATION predictions reach `target` accuracy."""
    confidence, correct = p_val.max(axis=1), p_val.argmax(axis=1) == y_val
    for t in np.arange(0.34, 1.0, 0.01):
        accepted = confidence >= t
        if accepted.any() and correct[accepted].mean() >= target:
            return round(float(t), 2)
    return 0.99


def decide(p, threshold):
    """p: 3 probabilities. Returns (class or None, advice)."""
    k = int(np.argmax(p))
    return (k, ACTIONS[k]) if p[k] >= threshold else (None, UNSURE)
