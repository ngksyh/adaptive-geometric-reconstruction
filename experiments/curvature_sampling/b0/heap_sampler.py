"""Maintain 02-A segment scores after a single midpoint insertion."""

from dataclasses import dataclass
import heapq
from math import sqrt


METHODS = ("A", "B", "C", "D", "E", "F", "DT")


@dataclass(eq=False, slots=True)
class Node:
    x: float
    y: float
    k: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None
    version: int = 0
    score: float = 0.0


@dataclass(frozen=True, slots=True)
class Decision:
    left: Node
    right: Node
    score: float
    fallback: bool

    @property
    def midpoint(self):
        return (self.left.x + self.right.x) / 2


def length(a, b):
    dx, dy = b.x - a.x, b.y - a.y
    # Preserve the sum/sqrt order used by NumPy's two-coordinate norm in 02-A.
    return sqrt(dx * dx + dy * dy)


def curvature(a, b, c):
    left_x, left_y = b.x - a.x, b.y - a.y
    right_x, right_y = c.x - b.x, c.y - b.y
    determinant = abs(left_x * right_y - left_y * right_x)
    denominator = (length(a, b) * length(b, c)) * length(a, c)
    return 2 * determinant / denominator if denominator else 0.0


def segment_score(a, b, method):
    if method == "A":
        return b.x - a.x
    chord = length(a, b)
    if method == "B":
        return chord
    if method == "F":
        return chord * ((a.k * a.k + b.k * b.k) / 2)
    if method == "DT":
        return chord * ((sqrt(a.k) + sqrt(b.k)) / 2)
    mean = (a.k + b.k) / 2
    return chord * (mean if method == "C" else sqrt(mean))


class Sampler:
    def __init__(self, points, method, oracle_k=None):
        if method not in METHODS or (method == "E") != (oracle_k is not None):
            raise ValueError("Only method E accepts and requires oracle curvature")
        nodes = [Node(x, y) for x, y in points]
        if len(nodes) < 3 or any(a.x >= b.x for a, b in zip(nodes, nodes[1:])):
            raise ValueError("At least three points with increasing x are required")
        self.method = method
        self.size = len(nodes)
        self.head, self.tail = nodes[0], nodes[-1]
        self.scores, self.widths = [], []
        for a, b in zip(nodes, nodes[1:]):
            a.right, b.left = b, a
        if method == "E":
            for node, k in zip(nodes, oracle_k, strict=True):
                node.k = k
        else:
            self.update_curvature(nodes[1:-1])
        for node in nodes[:-1]:
            self.refresh(node)

    def update_curvature(self, interior):
        changed = set(interior)
        for node in interior:
            node.k = curvature(node.left, node, node.right)
        for end, neighbor in ((self.head, self.head.right), (self.tail, self.tail.left)):
            if neighbor in changed:
                end.k = neighbor.k
                changed.add(end)
        return changed

    def refresh(self, node):
        node.version += 1
        node.score = segment_score(node, node.right, self.method)
        # The left coordinate is an immutable, unique segment anchor.
        heapq.heappush(self.scores, (-node.score, node.x, node.version, node))
        if self.method not in ("A", "B"):
            heapq.heappush(self.widths, (node.x - node.right.x, node.x, node.version, node))

    @staticmethod
    def best(heap):
        while heap[0][2] != heap[0][3].version:
            heapq.heappop(heap)
        return heap[0][3]

    def choose(self):
        left = self.best(self.scores)
        if left.score > 0:
            return Decision(left, left.right, left.score, False)
        left = self.best(self.widths)
        return Decision(left, left.right, left.right.x - left.x, True)

    def insert(self, decision, point, oracle_k=None):
        if (self.method == "E") != (oracle_k is not None):
            raise ValueError("Only method E accepts and requires oracle curvature")
        left, right = decision.left, decision.right
        if (left.right is not right or point[0] != decision.midpoint
                or not left.x < point[0] < right.x):
            raise ValueError("Expected a distinct midpoint of the current interval")
        new = Node(*point, left=left, right=right)
        left.right = right.left = new
        self.size += 1
        affected = {left, new}
        if self.method == "E":
            new.k = oracle_k
        else:
            interior = [node for node in (left, new, right) if node.left and node.right]
            for node in self.update_curvature(interior):
                affected.add(node)
                if node.left:
                    affected.add(node.left)
        for node in affected:
            if node.right:
                self.refresh(node)
        for heap in (self.scores, self.widths):
            if len(heap) > 3 * (self.size - 1) + 32:
                heap[:] = [entry for entry in heap if entry[2] == entry[3].version]
                heapq.heapify(heap)

    def points(self):
        node = self.head
        while node:
            yield node
            node = node.right
