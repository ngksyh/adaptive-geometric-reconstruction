"""Sampling scores built from ordered observations or supplied node curvature."""

import numpy as np
from geometry import chord_lengths, leftmost_max_index, menger


METHODS = ("A", "B", "C", "D", "E")


def select(points, method, node_curvature=None):
    if method not in METHODS or (method == "E") != (node_curvature is not None):
        raise ValueError("Exactly method E takes oracle curvature")
    k = np.asarray(node_curvature) if method == "E" else menger(points)
    differences = np.diff(points, axis=0)
    widths = differences[:, 0]
    lengths = chord_lengths(differences)
    mean_k = (k[:-1] + k[1:]) / 2
    if method == "A":
        scores = widths
    elif method == "B":
        scores = lengths
    else:
        scores = lengths * (mean_k if method == "C" else np.sqrt(mean_k))
    fallback = not np.any(scores)
    if fallback:
        scores = widths
    return k, scores, leftmost_max_index(scores), bool(fallback)
