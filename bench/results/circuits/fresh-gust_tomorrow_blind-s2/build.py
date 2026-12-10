"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([3], act="relu")

T_F2 = 37.065          # gap between last c1 (37.060) and first c0 (37.072) when sorted by f2
SAT = 0.5              # c1 evidence saturates 0.5 std below the threshold
T_SAT = lib.raw("f2", lib.z("f2", T_F2) - SAT)   # ~36.79 raw

lib.hinge(net, 0, 0, "f2", T_F2, scale=1, above=True)
lib.hinge(net, 0, 1, "f2", T_F2, scale=1, above=False)
lib.hinge(net, 0, 2, "f2", T_SAT, scale=1, above=False)
net.describe(0, 0, "f2 above 37.065, std units -> linear evidence for c0")
net.describe(0, 1, "f2 below 37.065, std units -> evidence for c1")
net.describe(0, 2, "f2 below ~36.79 -> subtracted from u1 so c1 evidence caps (12 low-f2 rows: 10 c1, 2 c0)")

K = 4.0    # logits per std of f2 near the threshold
# score = logit(c1) - logit(c0) = K*(u1 - u2) - K*u0  -> capped at K*SAT = 2 on the c1 side
w = np.array([-K, K, -K])
net.W[1][1, :] = w / 2
net.W[1][0, :] = -w / 2
net.b[1][:] = 0.0

net.save()
