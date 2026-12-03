"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([6], act="relu")


def ramp(u, name, lo, hi):
    """Units u, u+1 such that (h[u] - h[u+1]) is a 0->1 ramp as raw `name` goes from lo to hi
    (lo > hi gives a ramp that rises as the feature falls)."""
    width = abs(hi - lo)
    up = hi > lo
    lib.hinge(net, 0, u, name, lo, scale=lib.per_raw(name, 1.0 / width), above=up)
    lib.hinge(net, 0, u + 1, name, hi, scale=lib.per_raw(name, 1.0 / width), above=up)


# f10 is the dominant signal: c1 almost exclusively when f10 > ~8.1
ramp(0, "f10", 7.7, 8.3)
net.describe(0, 0, "f10 above 7.7 (reaches 1 at 8.3)")
net.describe(0, 1, "f10 above 8.3 (subtracted -> caps f10 ramp at 1)")
# f4 (correlated with f10/f5): high values support c1
ramp(2, "f4", 14.0, 17.0)
net.describe(0, 2, "f4 above 14 (reaches 1 at 17)")
net.describe(0, 3, "f4 above 17 (subtracted -> caps f4 ramp at 1)")
# f8: low (more negative) values support c1
ramp(4, "f8", -39.0, -43.0)
net.describe(0, 4, "f8 below -39 (reaches 1 at -43)")
net.describe(0, 5, "f8 below -43 (subtracted -> caps f8 ramp at 1)")

# d = logit(c1) - logit(c0) = 4*r10 + 1*r4 + 1*r8 - 3
w = np.array([4.0, -4.0, 1.0, -1.0, 1.0, -1.0])
bias = -3.0
net.W[1][1] = w / 2
net.W[1][0] = -w / 2
net.b[1][1] = bias / 2
net.b[1][0] = -bias / 2
net.save()
