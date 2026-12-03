"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([2], act="relu")
f2, f7, f13 = lib.feat("f2"), lib.feat("f7"), lib.feat("f13")
T = -0.2   # threshold on the score (z units), chosen from the sorted score
K = 0.6   # logit slope per unit of score

# Score S = -z(f2) + z(f7) - z(f13): low f2, high f7, low f13 all point to c1.
w = np.zeros(lib.N_IN)
w[f2], w[f7], w[f13] = -1.0, 1.0, -1.0
net.W[0][0], net.b[0][0] = w, -T
net.W[0][1], net.b[0][1] = -w, T
net.describe(0, 0, "relu(S - T): evidence for c1 (low f2, high f7, low f13)")
net.describe(0, 1, "relu(T - S): evidence for c0 (high f2, low f7, high f13)")

# read-out: logit_c1 - logit_c0 = K * (S - T)
net.W[1][1] = [K, -K]
net.save()
