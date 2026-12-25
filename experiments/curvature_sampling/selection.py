"""Sampling scores built from ordered observations or supplied node curvature."""

import numpy as np


METHODS = ("A", "B", "C", "D", "E")


def menger(points):
    """Nonnegative three-point curvature, with the nearest value at each end."""
    points = np.asarray(points, dtype=float)
    left = points[1:-1] - points[:-2]
    right = points[2:] - points[1:-1]
    chord = points[2:] - points[:-2]
    determinant = np.abs(left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0])
    lengths = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    denominator = lengths * np.linalg.norm(chord, axis=1)
    interior = np.divide(2 * determinant, denominator, out=np.zeros_like(determinant),
                         where=denominator > 0)
    return np.pad(interior, 1, mode="edge")


def select(points, method, node_curvature=None):
    if method not in METHODS or (method == "E") != (node_curvature is not None):
        raise ValueError("Exactly method E takes oracle curvature")
    k = np.asarray(node_curvature) if method == "E" else menger(points)
    differences = np.diff(points, axis=0)
    widths = differences[:, 0]
    lengths = np.linalg.norm(differences, axis=1)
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
    return k, scores, int(np.argmax(scores)), bool(fallback)
