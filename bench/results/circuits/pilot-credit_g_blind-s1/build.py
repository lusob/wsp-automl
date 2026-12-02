"""build.py — write the network by hand here (see BRIEF.md and lib.py).

One hand-set additive score s = log-odds(c1), built from the strongest categorical signals,
passed through a relu pair (s+ and s-) and read out as logit_c1 - logit_c0 = s.
"""
import numpy as np
import lib

net = lib.Net([2], act="relu")
f = lib.feat

# Hand-chosen log-odds contributions (shrunk toward 0 because levels are small).
contrib = {
    "f2=L0": -1.5,   # 4/5 c0: strongest bad-risk level
    "f2=L2": +0.8,   # 14/16 c1
    "f2=L3": -0.3,
    "f9=L0": -0.4,   # 50/50, below the 69% prior
    "f9=L1": +0.8,   # 9/9 c1
    "f9=L2": +0.5,   # 2/2 c1
    "f6=L2": +0.8,   # 9/9 c1
    "f6=L1": -0.3,   # 50/50
    "f3=L2": -0.5,   # 1/1 c0
    "f3=L1": +0.3,   # 7/8 c1
    # weaker secondary signals, heavily shrunk
    "f17=L1": -0.4,  # 2/3 c0
    "f20=L0": -0.3,  # 3/7 c0
    "f18=L1": +0.3,  # 5/5 c1
}
prior = np.log(22 / 10)  # ~0.79

w = np.zeros(lib.N_IN)
for k, v in contrib.items():
    w[f(k)] = v

net.W[0][0] = w
net.b[0][0] = prior
net.W[0][1] = -w
net.b[0][1] = -prior
net.describe(0, 0, "positive part of good-risk score s (prior + f2/f9/f6/f3 level evidence)")
net.describe(0, 1, "negative part of score s (evidence for c0)")

# logit_c1 - logit_c0 = h0 - h1 = s, split symmetrically
net.W[1][1] = [0.5, -0.5]
net.W[1][0] = [-0.5, 0.5]
net.save()
