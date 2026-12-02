"""build.py — hand-written network.

Story: c1 (75%) is the default. c0 only shows up when f2 sits at its floor (< 11);
among those, low f1 (< 12.5, equivalently high f4) is decisive, and f1 below ~14
with f2 at its very lowest level (~10.34) is a weaker hint of c0.
f4 is a perfect linear mirror of f1 (r = -1), so only f1 is used.
"""
import numpy as np
import lib

net = lib.Net([4, 3], act="sigmoid")
W0, b0, W1, b1, W2, b2 = net.W[0], net.b[0], net.W[1], net.b[1], net.W[2], net.b[2]


def step_below(u, name, thr, slope_raw):
    """sigmoid(slope_raw * (thr - x)) in raw units: ~1 when x < thr."""
    j = lib.feat(name)
    W0[u, j] = -lib.per_raw(name, slope_raw)
    b0[u] = slope_raw * (thr - lib.spec["features"][j]["mean"])


# Layer 1: step detectors
step_below(0, "f2", 11.1, 10.0)   # f2 < 11.1 (values 9.8-10.86 vs >= 11.37)
net.describe(0, 0, "f2 low: f2 < 11.1 (step)")
step_below(1, "f1", 12.45, 8.0)   # f1< 12.45 (<= 12.11 vs >= 12.80)
net.describe(0, 1, "f1 low: f1 < 12.45 (step)")
step_below(2, "f2", 10.5, 10.0)   # f2 at its floor (10.34 or below)
net.describe(0, 2, "f2 at floor: f2 < 10.5 (step)")
step_below(3, "f1", 14.0, 6.0)    # f1 below ~median
net.describe(0, 3, "f1 below median: f1 < 14 (step)")

# Layer 2: ANDs  sigmoid(6a + 6b - 9)
W1[0, 0], W1[0, 1], b1[0] = 6.0, 6.0, -9.0
net.describe(1, 0, "STRONG c0 rule: f2 low AND f1 low")
W1[1, 2], W1[1, 3], b1[1] = 6.0, 6.0, -9.0
net.describe(1, 1, "weak c0 rule: f2 at floor AND f1 below median")

W1[2, 0], b1[2] = 6.0, -3.0
net.describe(1, 2, "pass-through of f2 low (c0 only ever occurs here)")

# Read-out (logit c1 - logit c0):
#   f2 high            -> +2.5   (15/15 rows are c1)
#   f2 low, no rule    -> +1.1   (~25% c0)
#   weak rule          -> -0.5   (2 of 3 rows c0)
#   strong rule        -> ~-3.5  (4 of 4 rows c0)
W2[0, 0], W2[0, 1], W2[0, 2] = 4.5, 1.6, 0.0
W2[1, 2] = -1.4
b2[0], b2[1] = 0.0, 2.5

net.save()
