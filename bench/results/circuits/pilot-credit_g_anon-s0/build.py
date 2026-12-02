"""build.py — hand-written credit-style scorecard as a tiny MLP.

A single hand-set linear "goodness" score s (positive -> class c1) is built from the
features an expert would trust; it is passed through a relu pair (relu(s), relu(-s))
and read out as logit_c1 - logit_c0 = s.
"""
import numpy as np
import lib

F = lib.feat
w = np.zeros(lib.N_IN)

# f1 (strongest categorical): L3 / L2 good, L1 bad, L0 mixed
w[F("f1=L3")] = +1.5
w[F("f1=L2")] = +1.0
w[F("f1=L0")] = -0.2
w[F("f1=L1")] = -1.5
# f2 (duration-like): longer -> worse
w[F("f2")] = -0.8
# f5 (amount-like): larger -> worse
w[F("f5")] = -0.4
# f4: L6/L8 good, L4/L0 bad
w[F("f4=L6")] = +0.8
w[F("f4=L8")] = +0.5
w[F("f4=L4")] = -1.0
w[F("f4=L0")] = -0.8
# f12: L3 good, L2 bad
w[F("f12=L3")] = +1.0
w[F("f12=L2")] = -0.8
# f6: L0 bad, L1/L3/L4 good
w[F("f6=L0")] = -0.5
w[F("f6=L1")] = +0.3
w[F("f6=L3")] = +0.3
w[F("f6=L4")] = +0.3
# f15: L0 bad
w[F("f15=L0")] = -1.0
bias = 0.6  # prior toward majority class c1

net = lib.Net([3], act="relu")
net.W[0][0] = w
net.b[0][0] = bias
net.W[0][1] = -w
net.b[0][1] = -bias
net.describe(0, 0, "relu(+score): evidence for c1 (good) from f1, f4, f12, f6, short f2, small f5")
net.describe(0, 1, "relu(-score): evidence for c0 (bad): f1=L1, f4=L4/L0, f12=L2, long f2, large f5, f15=L0")

# logit_c1 = s/2, logit_c0 = -s/2  -> difference = s
net.W[1][1] = [+0.5, -0.5, 0]
net.W[1][0] = [-0.5, +0.5, 0]

# extra risk for very large f5 (amount-like) beyond ~5000: -0.6 per std above it
lib.hinge(net, 0, 2, "f5", 5000, scale=1.0)
net.describe(0, 2, "f5 above 5000 (rises 1 per std): very large amounts are riskier")
net.W[1][1, 2] = -0.3
net.W[1][0, 2] = +0.3
net.save()
