"""build.py — hand-written network: c1 needs f7=L3, is likelier as f5 falls,
and likelier when f3 and f4 are jointly extreme in the same direction."""
import numpy as np
import lib

net = lib.Net([3], act="relu")
GATE = 6.0  # subtracted when f7 != L3, large enough to silence a unit
L3, F3, F4 = lib.feat("f7=L3"), lib.feat("f3"), lib.feat("f4")

# u0: how far f5 is below -29.93 (in std), only when f7 = L3
lib.hinge(net, 0, 0, "f5", -29.93, scale=1.0, above=False)
net.W[0][0, L3] = GATE
net.b[0][0] -= GATE
net.describe(0, 0, "f7=L3 AND f5 below -29.93 (rises 1 per std)")

# u1 / u2: f3 and f4 both low / both high; fires when the z-sum passes 1.5
CORNER = 1.5
for u, sign, word in [(1, -1.0, "low"), (2, 1.0, "high")]:
    net.W[0][u, F3] = sign
    net.W[0][u, F4] = sign
    net.W[0][u, L3] = GATE
    net.b[0][u] = -CORNER - GATE
    net.describe(0, u, f"f7=L3 AND f3, f4 jointly {word} (z-sum beyond 1.5)")

# margin = logit(c1) - logit(c0), split evenly over the two logits
BASE = -2.5
w = np.array([1.2, 1.7, 1.7])  # the same weight for both corners, by symmetry
net.W[1][1, :] = w / 2
net.W[1][0, :] = -w / 2
net.b[1][:] = [-BASE / 2, BASE / 2]
net.save()
