"""build.py — hand-written circuit.

Rule: rows with LOW f2 (< ~11.4) AND HIGH f3 (> ~15.8) are mostly c0 (6 of 10 in train);
everywhere else c1 dominates (18 of 20). Two sigmoid step detectors, AND via read-out bias.
"""
import numpy as np
import lib

net = lib.Net([2], act="sigmoid")

# unit 0: f2 low — step below 11.37 (midway between observed 10.86 and 11.88)
lib.hinge(net, 0, 0, "f2", 11.37, scale=10, above=False)
net.describe(0, 0, "f2 low: ~1 when f2 < 11.4, ~0 above")

# unit 1: f3 high — step above 15.81 (midway between observed 15.61 and 16.02)
lib.hinge(net, 0, 1, "f3", 15.81, scale=15, above=True)
net.describe(0, 1, "f3 high: ~1 when f3 > 15.8, ~0 below")

# read-out: logit_c0 - logit_c1 = 1.5*A + 1.5*B - 2.6
#   both on -> +0.4 (c0, ~60%); one on -> -1.1; none -> -2.6 (c1, prior-like)
net.W[1][0] = [1.5, 1.5]
net.b[1][0] = -2.6
net.W[1][1] = [0.0, 0.0]
net.b[1][1] = 0.0

net.save()
