"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Rule: c1 when f1 is in a mid band (4.5 .. 10) AND the combined score z(f13)+z(f14) is low (< -0.58).
Everything else -> c0 (prior).
"""
import numpy as np
import lib

net = lib.Net([6, 2], act="relu")
W0, b0 = net.W[0], net.b[0]
F1, F13, F14 = lib.feat("f1"), lib.feat("f13"), lib.feat("f14")

S = 8.0  # step sharpness for f1 edges (per z unit)
lo, hi = lib.z("f1", 4.5), lib.z("f1", 10.0)
# A = clip(S*(z1-lo), 0, 1) = u0 - u1
W0[0, F1], b0[0] = S, -S * lo
W0[1, F1], b0[1] = S, -S * lo - 1
# B = clip(S*(hi-z1), 0, 1) = u2 - u3
W0[2, F1], b0[2] = -S, S * hi
W0[3, F1], b0[3] = -S, S * hi - 1
# C = clip(K*(-(z13+z14) - T), 0, 1) = u4 - u5
K, T = 10.0, 0.58
W0[4, F13], W0[4, F14], b0[4] = -K, -K, -K * T
W0[5, F13], W0[5, F14], b0[5] = -K, -K, -K * T - 1

net.describe(0, 0, "f1 rising past 4.5 (ramp)")
net.describe(0, 1, "f1 rising past 4.5, offset 1 (u0-u1 = step f1>4.5)")
net.describe(0, 2, "f1 falling below 10 (ramp)")
net.describe(0, 3, "f1 below 10, offset 1 (u2-u3 = step f1<10)")
net.describe(0, 4, "low f13+f14 score: ramp when z13+z14 < -0.58")
net.describe(0, 5, "same, offset 1 (u4-u5 = step 'f13+f14 low')")

# layer 2
W1, b1 = net.W[1], net.b[1]
# AND of the three steps: relu(A + B + C - 2)
W1[0] = [1, -1, 1, -1, 1, -1]
b1[0] = -2
# NOT A (f1 below 4.5): relu(1 - A)
W1[1] = [-1, 1, 0, 0, 0, 0]
b1[1] = 1
net.describe(1, 0, "AND: f1 in 4.5..10 and f13+f14 low -> c1 evidence")
net.describe(1, 1, "f1 below 4.5 -> extra c0 evidence")

# read-out: logit c0 = 0, logit c1 = prior + evidence
W2, b2 = net.W[2], net.b[2]
b2[1] = -1.2   # base rate outside the rule: ~4/18 c1
W2[1, 0] = 3.4  # rule fires -> logit +2.2 (p~0.9)
W2[1, 1] = -1.1 # f1 < 4.5 -> logit -2.3 (p~0.09)
net.save()
