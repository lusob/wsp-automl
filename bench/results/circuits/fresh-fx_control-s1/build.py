"""build.py — hand-written FX direction network: three saturating votes, small logits."""
import numpy as np
import lib

net = lib.Net([3], act="tanh")

# unit 0: 20-day trend, centred on zero return, saturates for big moves
j = lib.feat("ret_20d_pct")
net.W[0][0, j] = 0.8
net.b[0][0] = -0.8 * lib.z("ret_20d_pct", 0.0)
net.describe(0, 0, "20-day euro trend (+ = euro has been rising), saturating")

# unit 1: last-day move, centred on zero return
j = lib.feat("ret_1d_pct")
net.W[0][1, j] = 0.8
net.b[0][1] = -0.8 * lib.z("ret_1d_pct", 0.0)
net.describe(0, 1, "last-day euro move (+ = rose), saturating")

# unit 2: emerging-market flag, about +0.75 for EM and -0.8 for developed
net.W[0][2, lib.feat("emerging_market")] = 1.0
net.describe(0, 2, "emerging-market currency (+) vs developed (-)")

# read-out: log-odds(up) = 0.6*trend + 0.4*last day - 0.4*EM + prior, split over the two logits
votes = np.array([0.6, 0.4, -0.4])
prior = 0.0  # 15 vs 17 rows is indistinguishable from a coin flip
net.W[1][1] = votes / 2
net.W[1][0] = -votes / 2
net.b[1][1] = prior / 2
net.b[1][0] = -prior / 2

net.save()
