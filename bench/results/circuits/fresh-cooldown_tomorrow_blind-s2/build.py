"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Rule found by inspection: every c0 row has very low f14 (< -18.4); within that low-f14 group,
# c0 rows also have low f7 (< -39.3) and f6 above its lowest level (12.53).
# Soft AND of three sigmoid detectors -> c0; otherwise c1 (the 84% majority).
net = lib.Net([3], act="sigmoid")

lib.hinge(net, 0, 0, "f14", -18.4, scale=6, above=False)
net.describe(0, 0, "f14 below -18.4 (soft step)")
lib.hinge(net, 0, 1, "f7", -39.3, scale=5, above=False)
net.describe(0, 1, "f7 below -39.3 (soft step)")
lib.hinge(net, 0, 2, "f6", 13.4, scale=6, above=True)
net.describe(0, 2, "f6 above its lowest level 12.53 (soft step)")

# logit(c0) = 4*(A+B+C) - 10  -> +2 when all three fire, -2 with two, -6 with one; logit(c1) = 0
net.W[1][0, :] = [4.0, 4.0, 4.0]
net.b[1][0] = -10.0
net.W[1][1, :] = 0.0
net.b[1][1] = 0.0
net.save()
