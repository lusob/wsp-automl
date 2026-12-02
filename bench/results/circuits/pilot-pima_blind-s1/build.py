"""build.py — hand-written network: linear risk score for class c1, passed through a relu pair."""
import numpy as np
import lib

net = lib.Net([2], act="relu")
# hand-set risk score in z units (direction from class-conditional means; magnitudes roughly by separation)
w = {"f5": -1.0, "f7": 0.7, "f8": -0.5, "f2": -0.4, "f4": 0.6}
for name, v in w.items():
    net.W[0][0, lib.feat(name)] = v
    net.W[0][1, lib.feat(name)] = -v
net.describe(0, 0, "c1 risk score, positive part: low f5, high f7, low f8, low f2, high f4")
net.describe(0, 1, "c1 risk score, negative part (same score, sign flipped)")

K = 1.5                      # logit gap per unit of score
prior = np.log(11 / 21)      # c1 vs c0 base rate
net.W[1][1] = [K, -K]        # logit_c1 = K * score + prior
net.b[1][1] = prior
net.save()
