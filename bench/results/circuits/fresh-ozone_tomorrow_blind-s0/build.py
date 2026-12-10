"""build.py — hand-written network: saturating f9 ramp + small linear evidence score."""
import numpy as np
import lib

net = lib.Net([4], act="relu")
S = lib.spec["features"][lib.feat("f9")]["std"]

# Units 0/1: f9 ramp. (u0 - u1) goes 0 -> 1 as f9 falls from 8.80 to 8.45, then stays at 1,
# so the long low tail of f9 cannot dominate. Centre 8.625 = middle of the empty gap 8.52..8.72.
HI, LO = 8.80, 8.45
hs = S / (HI - LO)
lib.hinge(net, 0, 0, "f9", HI, scale=hs, above=False)
lib.hinge(net, 0, 1, "f9", LO, scale=hs, above=False)
net.describe(0, 0, "f9 below 8.80 (1 unit per 0.35 raw)")
net.describe(0, 1, "f9 below 8.45 (subtracted: saturates the f9 ramp)")

# Units 2/3: linear evidence for c1, passed through as a relu pair.
evidence = {"f8": 0.7, "f10": -0.5, "f1": -0.3, "f2": -0.4, "f3": 0.2}
for name, w in evidence.items():
    net.W[0][2, lib.feat(name)] = w
    net.W[0][3, lib.feat(name)] = -w
net.describe(0, 2, "c1 evidence: high f8, f3; low f10, f1, f2")
net.describe(0, 3, "c0 evidence: the negative part of the same score")

# Read-out: margin(c1 - c0) = RAMP*(u0-u1) + EV*(u2-u3) + BIAS, split over both logits.
RAMP, EV, BIAS = 5.0, 1.0, -2.6
m = np.array([RAMP, -RAMP, EV, -EV])
net.W[1][1] = m / 2
net.W[1][0] = -m / 2
net.b[1][:] = [-BIAS / 2, BIAS / 2]
net.save()
