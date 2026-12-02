"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Reading of the data (looks like donor records): f1 = months since last visit (recency),
f2 = number of visits, f3 = 250*f2 (redundant), f4 = months since first visit.
Class c0 (minority) = people who are recent AND visit often relative to their tenure.

Score for c0 (raw units):
    d = K * [ (f2 - 0.24*f4)  -  (f1 - 2)  -  0.2 ]
      - f2 - 0.24*f4 : surplus visits over a pace of ~1 visit per 4 months
      - f1 - 2       : each month since the last visit beyond 2 costs one "visit"
The score is clipped to [-LO, HI] so that very lapsed / very regular people are not
predicted with absurd confidence.
"""
import numpy as np
import lib

K, PACE, OFFSET = 1.5, 0.24, 0.2
LO, HI = 1.8, 3.0   # floor ~ log(0.14/0.86): ~1 in 7 low-score people are still c0

# linear score d0 in raw units -> z-input weights
raw_w = {"f2": K, "f4": -K * PACE, "f1": -K}
raw_c = K * (2.0 - OFFSET)
w = np.zeros(lib.N_IN)
c = raw_c
for name, s in raw_w.items():
    j = lib.feat(name)
    f = lib.spec["features"][j]
    w[j] = lib.per_raw(name, s)
    c += s * f["mean"]          # z*std + mean = raw  ->  s*raw = w*z + s*mean

net = lib.Net([2], act="relu")
# unit 0: relu(d0 + LO)   unit 1: relu(d0 - HI)   ->  clip(d0, -LO, HI) = u0 - u1 - LO
net.W[0][0], net.b[0][0] = w, c + LO
net.W[0][1], net.b[0][1] = w, c - HI
net.describe(0, 0, "commitment score (visit surplus over 1 per 4 months, minus months since last visit beyond 2), floored at -1.8")
net.describe(0, 1, "same score above +3 (used to cap confidence)")

# read-out: logit c0 = clip(d0), logit c1 = 0
net.W[1][0] = [1.0, -1.0]
net.b[1][0] = -LO
net.W[1][1] = [0.0, 0.0]
net.b[1][1] = 0.0
net.save()
