"""The shortlist: every defect that is still plausible (conformal prediction)."""
import numpy as np


def conformal_threshold(probabilities, labels, alpha):
    """Lowest probability a defect needs to stay on the shortlist (split conformal, LAC score)."""
    scores = np.sort(1 - probabilities[np.arange(len(labels)), labels])
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return 0.0 if rank > len(scores) else float(1 - scores[rank - 1])


def make_shortlist(probabilities, threshold):
    """Class indexes, most likely first. Always holds at least the top class."""
    order = np.argsort(-probabilities)
    return [int(i) for i in order if probabilities[i] >= threshold] or [int(order[0])]
