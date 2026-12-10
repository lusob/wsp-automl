"""build.py — hand-written linear score plus one interaction unit."""
import numpy as np
import lib

net = lib.Net([3], act="relu")
# Weights in z units, rounded from the class-mean gaps (f5 0.70, f4 0.49, f6 -0.36).
score = {"f5": 0.7, "f4": 0.5, "f6": -0.4}
for name, w in score.items():
    net.W[0][0, lib.feat(name)] = w
    net.W[0][1, lib.feat(name)] = -w
net.describe(0, 0, "evidence for c1: high f5, high f4, low f6")
net.describe(0, 1, "evidence for c0: low f5, low f4, high f6")

# Soft AND: the three z-scores must sum above 1.7 (about 0.6 std each).
for name in ("f1", "f2", "f4"):
    net.W[0][2, lib.feat(name)] = 1.0
net.b[0][2] = -1.7
net.describe(0, 2, "f1, f2 and f4 jointly high (z-sum above 1.7): evidence for c0")

net.W[1][1, :] = [0.6, -0.6, -0.75]
net.W[1][0, :] = [-0.6, 0.6, 0.75]
net.b[1][:] = [-0.1, 0.1]  # prior 0.125 plus a little to offset the c0-only unit
net.save()
