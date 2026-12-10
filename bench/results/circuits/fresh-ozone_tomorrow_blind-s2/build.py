"""build.py — hand-written additive evidence score for c1 vs c0."""
import numpy as np
import lib

net = lib.Net([5], act="relu")
W, b = net.W, net.b
std9 = lib.spec["features"][lib.feat("f9")]["std"]

# Units 0/1: saturating ramp "f9 is low": 0 at f9 >= 8.80, 1 at f9 <= 8.60 (centred on the class gap at 8.70)
s = std9 / 0.20
lib.hinge(net, 0, 0, "f9", 8.80, scale=s, above=False)
lib.hinge(net, 0, 1, "f9", 8.60, scale=s, above=False)
net.describe(0, 0, "f9 below 8.80 (reaches 1 at 8.60)")
net.describe(0, 1, "f9 below 8.60 (subtracted, so the f9 evidence saturates at 1)")

# Unit 2: f4 clearly low
lib.hinge(net, 0, 2, "f4", 14.0, scale=1.0, above=False)
net.describe(0, 2, "f4 below 14 (rises 1 per std)")

# Units 3/4: graded linear score passed through as a relu pair (f1 and f10 are near-duplicates: share weight)
for name, w in {"f1": -0.4, "f10": -0.4, "f5": 0.3, "f7": -0.2, "f2": -0.2}.items():
    W[0][3, lib.feat(name)] = w
    W[0][4, lib.feat(name)] = -w
net.describe(0, 3, "graded c1 evidence: low f1/f10, high f5, low f7, low f2")
net.describe(0, 4, "graded c0 evidence: the negative of unit 3")

# Read-out: margin = logit(c1) - logit(c0), split evenly over the two logits
margin = np.array([3.6, -3.6, 0.6, 1.0, -1.0])
bias = -2.0
W[1][1], W[1][0] = margin / 2, -margin / 2
b[1][1], b[1][0] = bias / 2, -bias / 2
net.save()
