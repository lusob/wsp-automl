"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([2], act="relu")
F = lib.feat

# Hand-set c1 risk score in z units: weights from class-mean gaps, f2/f14 halved-ish since r=0.90.
w = {"f14": -1.0, "f2": -0.6, "f3": 0.5, "f7": 0.5, "f13": -0.5}
T = 0.8   # decision threshold on the score (between class means -1.1 and 2.4, shifted for the 69% c0 prior)
K = 1.5   # logit gap per score unit

for name, v in w.items():
    net.W[0][0, F(name)] = v
    net.W[0][1, F(name)] = -v
net.b[0][0] = -T
net.b[0][1] = T
net.describe(0, 0, "c1 risk score above threshold: low f14/f2, high f3/f7, low f13")
net.describe(0, 1, "c1 risk score below threshold (evidence for c0)")

# logit1 - logit0 = K * (score - T)
net.W[1][1, 0] = K
net.W[1][1, 1] = -K
net.save()
