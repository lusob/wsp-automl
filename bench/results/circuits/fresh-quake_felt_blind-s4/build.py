"""build.py — hand-written additive risk score for the rare class c0.

score = f1 (capped) + f3 - f6 (capped) + 0.5*f8, all in z units; c0 when score > THR.
"""
import numpy as np
import lib

THR = 2.7     # score above which c0 is predicted
SLOPE = 1.5   # logit difference per unit of score

# (feature, z knot, contribution to the c0 score per unit, description)
UNITS = [
    ("f1", -1.0, +1.0, "f1 level (rises over its whole usual range): evidence for c0"),
    ("f1", +2.5, -1.0, "f1 extreme: cancels further growth of the f1 evidence (cap)"),
    ("f3", -2.0, +1.0, "f3 level: evidence for c0"),
    ("f6", -1.5, -1.0, "f6 level: evidence against c0"),
    ("f6", +3.0, +1.0, "f6 extreme: cancels further growth of the f6 evidence (cap)"),
    ("f8", -2.5, +0.5, "f8 level: weaker evidence for c0"),
]

net = lib.Net([len(UNITS)], act="relu")
offset = 0.0  # makes the hinge sum equal the plain z-score sum inside the usual range
for u, (name, knot, w, text) in enumerate(UNITS):
    lib.hinge(net, 0, u, name, lib.raw(name, knot))
    net.describe(0, u, text)
    net.W[1][0, u] = +0.5 * SLOPE * w
    net.W[1][1, u] = -0.5 * SLOPE * w
    if knot < 0:
        offset += w * knot

net.b[1][0] = +0.5 * SLOPE * (offset - THR)
net.b[1][1] = -0.5 * SLOPE * (offset - THR)
net.save()
