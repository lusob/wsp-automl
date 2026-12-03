"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([4], act="sigmoid")
f2, f4, f13 = lib.feat("f2"), lib.feat("f4"), lib.feat("f13")

# u0: step "f2 below 37.3" — very low f2 is almost always c1
lib.hinge(net, 0, 0, "f2", 37.3, scale=12, above=False)
net.describe(0, 0, "step: f2 below 37.3 (c1 evidence)")
# u1: step "f5 below -16.3" (f5 is pinned near -16 most of the time; a dip signals c1)
lib.hinge(net, 0, 1, "f5", -16.3, scale=10, above=False)
net.describe(0, 1, "step: f5 dipped below -16.3 (c1 evidence)")
# u2: step "f5 below -18.5" — an extreme dip cancels u1 (only seen with c0)
lib.hinge(net, 0, 2, "f5", -18.5, scale=5, above=False)
net.describe(0, 2, "step: f5 extremely low (< -18.5), cancels u1")
# u3: soft linear c1 score: low f2, high f4, low f13 (z units)
net.W[0][3, f2], net.W[0][3, f4], net.W[0][3, f13] = -1.0, 0.8, -0.5
net.describe(0, 3, "soft score sigmoid(-f2 + 0.8 f4 - 0.5 f13), c1 side")

# readout as logit difference d = logit1 - logit0
d = np.array([3.5, 3.5, -3.5, 1.5])
d_bias = -1.3 - 0.75  # prior of the 'no rule fires' group; centre u3 at 0.5
net.W[1][1] = d / 2
net.W[1][0] = -d / 2
net.b[1][:] = [-d_bias / 2, d_bias / 2]
net.save()
