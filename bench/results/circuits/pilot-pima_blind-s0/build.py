"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Hand-set risk score for class c1 (logit_c0 fixed at 0):
#   d = -2.0*clip(z(f5), -1, 1) + 1.0*z(f3) - 0.6*z(f8) - 0.7
# low f5 is the main c1 signal (class means differ by ~1 std) but saturates beyond 1 std;
# high f3 and low f8 are secondary, linear signals.
COEF = {"f5": -2.0, "f3": 1.0, "f8": -0.6}
BIAS = -0.7  # prior: c1 is the minority (log 11/21 ~ -0.65)

net = lib.Net([2 * len(COEF) + 2], act="relu")
for k, (name, c) in enumerate(COEF.items()):
    j = lib.feat(name)
    up, dn = 2 * k, 2 * k + 1
    net.W[0][up, j] = 1.0
    net.W[0][dn, j] = -1.0
    net.describe(0, up, f"{name} above its mean (relu(+z))")
    net.describe(0, dn, f"{name} below its mean (relu(-z))")
    net.W[1][1, up] = c
    net.W[1][1, dn] = -c

# saturation of f5: subtract the part beyond +/-1 std
c5 = COEF["f5"]
lib.hinge(net, 0, 6, "f5", lib.raw("f5", 1.0), scale=1.0, above=True)
lib.hinge(net, 0, 7, "f5", lib.raw("f5", -1.0), scale=1.0, above=False)
net.describe(0, 6, "f5 more than 1 std above mean (cancels further f5 effect)")
net.describe(0, 7, "f5 more than 1 std below mean (cancels further f5 effect)")
net.W[1][1, 6] = -c5
net.W[1][1, 7] = c5
net.b[1][1] = BIAS
net.save()
