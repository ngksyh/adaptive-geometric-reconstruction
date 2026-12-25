"""Fixed functions and their analytic derivatives.

Only the simulator and evaluator receive the cases. The selector receives
ordered samples, plus node curvature for the explicitly labelled Oracle.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Case:
    formula: str
    y: object
    first: object
    second: object

    def probe(self, x):
        return float(x), float(self.y(x))

    def curvature(self, x):
        return float(abs(self.second(x)) / (1 + self.first(x)**2)**1.5)


def gaussian(amplitude, center, width):
    def normalized(x):
        return (x - center) / width

    def height(x):
        return amplitude * np.exp(-normalized(x)**2)

    return (height, lambda x: -2 * normalized(x) * height(x) / width,
            lambda x: (4 * normalized(x)**2 - 2) * height(x) / width**2)


def peaks(base, *terms):
    def combine(order):
        return lambda x: (base if order == 0 else 0) + sum(term[order](x) for term in terms)

    return tuple(combine(order) for order in range(3))


def circle_root(x):
    return np.sqrt(0.65**2 - (x - 0.5)**2)


def tanh(x):
    return np.tanh(9 * (x - 0.52))


CASES = {
    "line": Case("0.25 + 0.5*x", lambda x: 0.25 + 0.5*x, lambda x: 0.5, lambda x: 0.0),
    "circle": Case("0.20 + sqrt(0.65^2 - (x-0.5)^2)",
                   lambda x: 0.20 + circle_root(x),
                   lambda x: -(x - 0.5) / circle_root(x),
                   lambda x: -0.65**2 / circle_root(x)**3),
    "parabola": Case("0.18 + 1.6*(x-0.35)^2",
                     lambda x: 0.18 + 1.6 * (x - 0.35)**2,
                     lambda x: 3.2 * (x - 0.35), lambda x: 3.2),
    "sine": Case("0.5 + 0.22*sin(4*pi*x + 0.4)",
                 lambda x: 0.5 + 0.22 * np.sin(4*np.pi*x + 0.4),
                 lambda x: 0.22 * (4*np.pi) * np.cos(4*np.pi*x + 0.4),
                 lambda x: -0.22 * (4*np.pi)**2 * np.sin(4*np.pi*x + 0.4)),
    "gaussian": Case("0.25 + 0.55*exp(-((x-0.44)/0.09)^2)",
                     *peaks(0.25, gaussian(0.55, 0.44, 0.09))),
    "multi": Case("0.20 + 0.38*exp(-((x-0.25)/0.10)^2) + 0.32*exp(-((x-0.72)/0.045)^2)",
                  *peaks(0.20, gaussian(0.38, 0.25, 0.10), gaussian(0.32, 0.72, 0.045))),
    "s_curve": Case("0.5 + 0.32*tanh(9*(x-0.52))",
                     lambda x: 0.5 + 0.32 * tanh(x),
                     lambda x: 0.32 * 9 * (1 - tanh(x)**2),
                     lambda x: -0.64 * 9**2 * tanh(x) * (1 - tanh(x)**2)),
    "narrow": Case("0.20 + 0.24*exp(-((x-0.24)/0.11)^2) + 0.50*exp(-((x-0.6875)/0.008)^2)",
                   *peaks(0.20, gaussian(0.24, 0.24, 0.11), gaussian(0.50, 0.6875, 0.008))),
}
