"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([2], act="relu")
i4, i5, i8 = lib.feat("f4"), lib.feat("f5"), lib.feat("f8")
# risk score for c1: low f5, low f8, low f4 (z units)
w = np.zeros(lib.N_IN)
w[i5], w[i8], w[i4] = -0.9, -0.9, -0.5
w[lib.feat("f2")] = -0.5  # low f2 also leans c1
T = 0.45  # decision threshold on the score (prior pushes it above the class midpoint ~0.3)
net.W[0][0] = w;  net.b[0][0] = -T
net.W[0][1] = -w; net.b[0][1] = T
net.describe(0, 0, "c1 risk score above threshold: relu(-0.9 z_f5 - 0.9 z_f8 - 0.5 z_f4 - 0.5 z_f2 - 0.45)")
net.describe(0, 1, "c1 risk score below threshold (mirror, evidence for c0)")
k = 2.0
net.W[1][1] = [k, -k]   # c1 logit
net.W[1][0] = [0, 0]
net.save()
