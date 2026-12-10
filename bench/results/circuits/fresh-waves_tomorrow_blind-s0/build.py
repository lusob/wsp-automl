"""build.py — hand-written additive evidence score, one relu pair per correlated feature group."""
import numpy as np
import lib

# Weights are in z units, set by hand from the class-mean differences. Correlated
# features share their group's evidence so that it is not counted several times.
GROUPS = [
    ("f4/f9 level (f11 opposes)", {"f4": 0.7, "f9": 0.8, "f11": -0.1}),
    ("low f2 / high f10", {"f2": -0.8, "f10": 0.6}),
    ("f1/f5 level", {"f1": 0.4, "f5": 0.2}),
    ("f8 level", {"f8": 0.3}),
]
BIAS = 1.2    # c1 is the majority class: an average row leans c1
SCALE = 1.4   # overall confidence (logit difference per unit of score)

net = lib.Net([2 * len(GROUPS)], act="relu")
for g, (name, weights) in enumerate(GROUPS):
    pos, neg = 2 * g, 2 * g + 1
    for col, w in weights.items():
        net.W[0][pos, lib.feat(col)] = w
        net.W[0][neg, lib.feat(col)] = -w
    net.describe(0, pos, f"{name}: evidence for c1")
    net.describe(0, neg, f"{name}: evidence for c0")
    net.W[1][1, pos], net.W[1][0, pos] = SCALE / 2, -SCALE / 2
    net.W[1][1, neg], net.W[1][0, neg] = -SCALE / 2, SCALE / 2

net.b[1][1] = SCALE * BIAS / 2
net.b[1][0] = -SCALE * BIAS / 2
net.save()
