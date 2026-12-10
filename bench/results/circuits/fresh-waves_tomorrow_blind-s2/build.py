"""build.py — hand-written network: one evidence score (as a relu pair) plus a low-f4 penalty."""
import numpy as np
import lib

net = lib.Net([3], act="relu")

# Evidence for c1, in z units: high f9 and f4 help, high f2 hurts, high f11 hurts slightly.
SCORE = {"f9": 1.0, "f4": 0.5, "f2": -1.0, "f11": -0.25}
CUT = -0.85  # score at which the classes are balanced (c1 is the majority, so below 0)

for name, w in SCORE.items():
    net.W[0][0, lib.feat(name)] = w
    net.W[0][1, lib.feat(name)] = -w
net.b[0][0] = -CUT
net.b[0][1] = CUT
net.describe(0, 0, "score f9 + 0.5 f4 - f2 - 0.25 f11 above the cut: evidence for c1")
net.describe(0, 1, "same score below the cut: evidence for c0")

# Very low f4 means c0 even when f2 looks good.
lib.hinge(net, 0, 2, "f4", 10.4, scale=1.0, above=False)
net.describe(0, 2, "f4 below 10.4 (rises 1 per std): extra evidence for c0")

# Read-out: logit(c1) - logit(c0) = 1.5*(score - CUT) - 1.5*low_f4
margin = np.array([1.5, -1.5, -1.5])
net.W[1][1] = margin / 2
net.W[1][0] = -margin / 2

net.save()
