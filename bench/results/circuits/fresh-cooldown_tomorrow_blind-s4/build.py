"""build.py — hand-written circuit: c0 is flagged by a 'moderately low f9' band."""
import numpy as np
import lib

net = lib.Net([4], act="relu")
S = 10.0  # ramp of 1 per 0.1 std -> near-step after clipping with a paired unit
HI, LO = 42.35, 39.35  # band edges on raw f9

# clipped step "f9 below HI" = u0 - u1 ; clipped step "f9 below LO" = u2 - u3
lib.hinge(net, 0, 0, "f9", HI, scale=S, above=False)
lib.hinge(net, 0, 1, "f9", HI, scale=S, above=False); net.b[0][1] -= 1.0
lib.hinge(net, 0, 2, "f9", LO, scale=S, above=False)
lib.hinge(net, 0, 3, "f9", LO, scale=S, above=False); net.b[0][3] -= 1.0
net.describe(0, 0, "ramp: f9 below 42.35")
net.describe(0, 1, "same ramp shifted by 1 (subtracting it clips u0 to a 0/1 step)")
net.describe(0, 2, "ramp: f9 below 39.35")
net.describe(0, 3, "same ramp shifted by 1 (clips u2 to a 0/1 step)")

# band = (u0 - u1) - (u2 - u3) = 1 when 39.35 < f9 < 42.35
band = np.array([1.0, -1.0, -1.0, 1.0])
W_BAND, PRIOR = 4.4, -3.0  # outside band c0 is rare (1/26 -> ~-3.3); inside ~4:1 c0
net.W[1][0] = W_BAND * band
net.b[1][0] = PRIOR
net.W[1][1] = 0.0
net.b[1][1] = 0.0
net.save()
