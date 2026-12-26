"""Deterministic geometry primitives for ordered samples of a graph."""

import numpy as np


def chord_lengths(differences):
    """Euclidean lengths of rows of coordinate differences."""
    return np.linalg.norm(differences, axis=1)


def menger(points):
    """Unsigned three-point curvature, copying the nearest estimate at endpoints."""
    points = np.asarray(points, dtype=float)
    left = points[1:-1] - points[:-2]
    right = points[2:] - points[1:-1]
    chord = points[2:] - points[:-2]
    determinant = np.abs(left[:, 0] * right[:, 1] - left[:, 1] * right[:, 0])
    lengths = chord_lengths(left) * chord_lengths(right)
    denominator = lengths * chord_lengths(chord)
    interior = np.divide(2 * determinant, denominator, out=np.zeros_like(determinant),
                         where=denominator > 0)
    return np.pad(interior, 1, mode="edge")


def interpolate_segment(x, a, ya, b, yb):
    """Evaluate the chord at x with the legacy divide-before-multiply order."""
    return ya + (yb - ya) * ((x - a) / (b - a))


def triangle_change(width, residual):
    """Unsigned area between the old chord and the two replacement chords."""
    return width * residual / 2


def leftmost_max_index(scores):
    """Return the first maximum in spatial order, without a tie tolerance."""
    return int(np.argmax(scores))
