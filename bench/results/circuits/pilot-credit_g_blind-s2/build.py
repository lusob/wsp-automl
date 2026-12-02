"""build.py — hand-written credit-style scorecard: one linear 'good (c1)' score, passed through a relu pair."""
import numpy as np
import lib

net = lib.Net([2], act="relu")

# Evidence for c1 (positive) vs c0 (negative), hand-set from per-level class shares,
# shrunk toward 0 because most levels have only a handful of rows.
cat_w = {
    "f2=L3": +1.0, "f2=L2": +0.2, "f2=L1": -0.2, "f2=L0": -0.5,   # f2 looks like an account-status column
    "f6=L0": -1.0, "f6=L3": +0.3,
    "f15=L3": -0.8, "f15=L2": +0.4, "f15=L0": +0.4,
    "f17=L1": -0.7, "f17=L2": -0.7,
    "f14=L2": -0.6, "f14=L6": -0.6, "f14=L0": +0.4,
    "f18=L1": -0.5, "f18=L3": +0.3,
    "f20=L1": -0.5, "f20=L0": +0.3,
    "f19=L4": +0.4, "f19=L1": -0.2,
    "f3=L4": +0.5,
    "f9=L4": -0.5,
}
num_w = {   # per std of the z-scored input
    "f11": -0.5,   # large f11 (amount-like, skewed) -> c0
    "f7": -0.4,    # high f7 -> c0
    "f12": -0.3,   # high f12 -> c0 (correlated with f11)
}
w = np.zeros(lib.N_IN)
for k, v in list(cat_w.items()) + list(num_w.items()):
    w[lib.feat(k)] = v
bias = np.log(22 / 10) - 0.25   # prior log-odds, minus mean of the (mostly negative) evidence terms

net.W[0][0] = w
net.b[0][0] = bias
net.W[0][1] = -w
net.b[0][1] = -bias
net.describe(0, 0, "relu(+score): positive part of the 'c1' scorecard")
net.describe(0, 1, "relu(-score): negative part of the 'c1' scorecard")

g = 1.5  # logit gain
net.W[1][1] = [g, -g]   # c1 logit = g*score
net.W[1][0] = [0, 0]    # c0 logit = 0
net.save()
