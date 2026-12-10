"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Risk score for class c0 (z units), weights from class-mean gaps:
#   s = -z(f9) + 0.5*z(f1) + 0.5*z(f10)   (c0: low f9, higher f1, higher f10)
w = np.zeros(lib.N_IN)
w[lib.feat("f9")] = -1.0
w[lib.feat("f1")] = 0.5
w[lib.feat("f10")] = 0.5

net = lib.Net([2], act="relu")
# unit 0: how far the score is above 1.3 (the c0-suspicious zone)
net.W[0][0] = w
net.b[0][0] = -1.3
net.describe(0, 0, "c0 risk score (low f9, high f1, high f10) above 1.3")
# unit 1: how far the score is below 0.5 (clearly ordinary -> more confident c1)
net.W[0][1] = -w
net.b[0][1] = 0.5
net.describe(0, 1, "c0 risk score below 0.5 (typical c1 profile)")

# read-out: c1 logit fixed at 0; c0 logit = prior (log 5/27 ~ -1.7) + evidence
net.W[1][0] = [2.5, -1.0]
net.b[1][0] = -1.7
net.W[1][1] = [0.0, 0.0]
net.b[1][1] = 0.0
net.save()
