"""build.py — hand-written network: c1 needs f7=L3 and low f3, with vetoes for extreme f2 / f5."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]
GATE = 60.0  # switches a unit off unless f7=L3
L3 = lib.feat("f7=L3")


def ramp_scale(name, lo, hi):
    """Scale that makes a hinge rise by exactly 1 between raw values lo and hi."""
    return 1.0 / abs(lib.z(name, hi) - lib.z(name, lo))


def gate_on_L3(u):
    W0[u, L3] += GATE
    b0[u] -= GATE


# u0 - u1 = saturating step "f3 low", 0 at -13.43 and 1 at -13.91, only when f7=L3
s = ramp_scale("f3", -13.43, -13.91)
lib.hinge(net, 0, 0, "f3", -13.43, scale=s, above=False); gate_on_L3(0)
lib.hinge(net, 0, 1, "f3", -13.91, scale=s, above=False); gate_on_L3(1)
net.describe(0, 0, "f7=L3 AND f3 below -13.43 (ramp start)")
net.describe(0, 1, "f7=L3 AND f3 below -13.91 (subtracted: saturates unit 0 at 1)")

# u2: f2 at its rare high value (0 at 44.89, 1 at 53.26)
lib.hinge(net, 0, 2, "f2", 44.89, scale=ramp_scale("f2", 44.89, 53.26))
net.describe(0, 2, "f2 high (veto on c1)")

# u3: f5 at the top of its range (0 at -29.93, 1 at -28.96)
lib.hinge(net, 0, 3, "f5", -29.93, scale=ramp_scale("f5", -29.93, -28.96))
net.describe(0, 3, "f5 very high (veto on c1)")

# u4: plain indicator f7=L3
W0[4, L3] = 1.0
net.describe(0, 4, "f7=L3 indicator")

# u5/u6: f4 passed through as a relu pair; u7: f1 low
W0[5, lib.feat("f4")] = 1.0
W0[6, lib.feat("f4")] = -1.0
net.describe(0, 5, "f4 above average (weakly against c1)")
net.describe(0, 6, "f4 below average (weakly for c1)")
lib.hinge(net, 0, 7, "f1", 44.18, scale=ramp_scale("f1", 41.55, 44.18), above=False)
net.describe(0, 7, "f1 at its low value (weakly against c1)")

# Read-out: evidence d = logit(c1) - logit(c0), split evenly between both logits
d = np.array([2.3, -2.3, -2.0, -2.0, 1.0, -0.2, 0.2, -0.3])
bias = -2.5
W1[1], W1[0] = d / 2, -d / 2
b1[1], b1[0] = bias / 2, -bias / 2

net.save()
