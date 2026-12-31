"""Plain full-batch GD and Adam. The model supplies exact analytical gradients."""
import numpy as np

from core import CONFIG

C = CONFIG["support"]


class Adam:
    def __init__(self, params):
        self.first = [np.zeros_like(p) for p in params]
        self.second = [np.zeros_like(p) for p in params]
        self.step_number = 0

    def update(self, params, gradients, rate):
        b1, b2 = C["adam_beta1"], C["adam_beta2"]
        self.step_number += 1
        correction1 = 1 - b1**self.step_number
        correction2 = np.sqrt(1 - b2**self.step_number)
        for p, g, m, v in zip(params, gradients, self.first, self.second, strict=True):
            m *= b1
            m += (1 - b1) * g
            v *= b2
            v += (1 - b2) * (g*g)
            p -= (rate / correction1)*m / (np.sqrt(v)/correction2 + C["adam_epsilon"])


def descent(params, gradients, rate, hidden_rate):
    for j, (p, grad) in enumerate(zip(params, gradients, strict=True)):
        p -= (rate if j == 0 else rate*hidden_rate)*grad
