"""Sign-only column observations and selection from the frozen initial model."""

from dataclasses import asdict, dataclass
from math import atan2, copysign, hypot, sqrt


STRATEGIES = ("uniform", "longest", "curvature", "disagreement", "history")


@dataclass(frozen=True)
class Column:
    x: float
    bracket: tuple
    queries: tuple

    @property
    def point(self):
        return self.x, sum(self.bracket) / 2

    def record(self):
        return {**asdict(self), "estimate": self.point, "cost": len(self.queries)}


def observe(x, sign):
    queries = []

    def probe(y):
        value = sign(x, y)
        queries.append({"x": x, "y": y, "sign": value})
        return value

    coarse = []
    for eighth in range(9):
        y = eighth / 8
        value = probe(y)
        if value == 0:
            return Column(x, (y, y), tuple(queries))
        coarse.append(value)
    crossings = [i for i in range(8) if coarse[i] != coarse[i + 1]]
    if len(crossings) != 1:
        raise ValueError(f"Expected a unique sign bracket at x={x}: {coarse}")
    i = crossings[0]
    low, high, low_sign = i / 8, (i + 1) / 8, coarse[i]
    for _ in range(8):
        middle = (low + high) / 2
        value = probe(middle)
        if value == 0:
            return Column(x, (middle, middle), tuple(queries))
        if value == low_sign:
            low = middle
        else:
            high = middle
    return Column(x, (low, high), tuple(queries))


def fit_side(a, b, neighbor):
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = hypot(dx, dy)
    nx, ny = neighbor[0] - a[0], neighbor[1] - a[1]
    u, v = (nx * dx + ny * dy) / length, (ny * dx - nx * dy) / length
    left, right = hypot(u, v), hypot(u - length, v)
    curvature = 2 * abs(v) / (left * right)
    if neighbor[0] < a[0]:
        turn = atan2(abs(v), -u)
    else:
        turn = atan2(abs(v), u - length)
    result = {"neighbor": neighbor, "u": u, "v": v, "curvature": curvature,
              "turn": turn, "disagreement": None, "reason": None}
    tolerance = 1e-12 * length
    if abs(u) <= tolerance or abs(u - length) <= tolerance:
        result["reason"] = "coincident_projection"
    elif abs(v) <= tolerance:
        result.update(disagreement=0.0, reason="collinear_limit",
                      normal_differences=[0.0] * 3)
    else:
        center = (u * (u - length) + v * v) / (2 * v)
        result["circle_center_v"] = center
        # A and B must define a unique graph branch, and C must lie on it.
        if abs(center) <= tolerance or (v - center) * center > tolerance * abs(center):
            result["reason"] = "ambiguous_arc" if abs(center) <= tolerance else "third_point_on_other_branch"
        else:
            differences = []
            for fraction in (0.25, 0.5, 0.75):
                s = length * fraction
                product = s * (s - length)
                circle = product / (center + copysign(sqrt(center * center - product), center))
                parabola = v * product / (u * (u - length))
                differences.append(abs(circle - parabola))
            result.update(disagreement=max(differences), normal_differences=differences)
    return result


def distance_to_bracket(y, bracket):
    return max(bracket[0] - y, y - bracket[1], 0.0)


def candidate_scores(columns):
    scores = []
    for i, (a, b) in enumerate(zip(columns, columns[1:])):
        length = hypot(b.x - a.x, b.point[1] - a.point[1])
        sides = [fit_side(a.point, b.point, columns[j].point)
                 for j in (i - 1, i + 2) if 0 <= j < len(columns)]
        mean_curvature = sum(side["curvature"] for side in sides) / len(sides)
        mean_turn = sum(side["turn"] for side in sides) / len(sides)
        valid = all(side["disagreement"] is not None for side in sides)
        disagreement = sum(side["disagreement"] for side in sides) / len(sides) if valid else None
        left, middle, right = columns[i - i % 2:i - i % 2 + 3]
        prediction = (left.point[1] + right.point[1]) / 2
        parent_error = distance_to_bracket(prediction, middle.bracket)
        width_ratio = (b.x - a.x) / (right.x - left.x)
        scores.append({
            "candidate": i, "interval": (a.x, b.x), "midpoint": (a.x + b.x) / 2,
            "uniform": -i, "longest": length,
            "curvature": mean_curvature * length**2 / 8, "disagreement": disagreement,
            "history": parent_error * width_ratio**2,
            "turn": mean_turn, "turn_times_chord": mean_turn * length,
            "sides": sides, "history_replay": {
                "parent": (left.x, right.x), "observed_x": middle.x,
                "predicted_y": prediction, "bracket": middle.bracket,
                "parent_error": parent_error, "width_ratio": width_ratio,
            },
        })
    return scores


def freeze_choices(scores):
    valid = [row for row in scores if row["disagreement"] is not None]
    choices = {}
    for strategy in STRATEGIES:
        fallback = strategy == "disagreement" and len(valid) != len(scores)
        key = "longest" if fallback else strategy
        ranking = sorted(scores, key=lambda row: (-row[key], row["interval"][0]))
        choices[strategy] = {"candidate": ranking[0]["candidate"], "score_used": key,
                             "ranking": [row["candidate"] for row in ranking],
                             "fallback": "incomplete_disagreement" if fallback else None}
    return choices
