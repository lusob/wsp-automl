"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([4], act="relu")
W0, b0 = net.W[0], net.b[0]
F = lib.feat

# --- Linear "c1-ness" score along the strongest marginal directions:
#     c1 rows have lower f11, lower f6, lower f3 than c0 rows.
S = {"f11": -1.0, "f6": -0.5, "f3": -0.5}
for name, w in S.items():
    W0[0, F(name)] = w
    W0[1, F(name)] = -w
net.describe(0, 0, "relu(+S), S = -z(f11) - 0.5 z(f6) - 0.5 z(f3): positive side of c1 score")
net.describe(0, 1, "relu(-S): negative side of c1 score (pair gives S linearly)")

# --- Gate: f5 sits at its cap (> -16.03). Almost all c1 rows are there; low f5 -> c0.
lib.hinge(net, 0, 2, "f5", -16.03, scale=30)
lib.hinge(net, 0, 3, "f5", -16.03, scale=30)
b0[3] -= 1.0
net.describe(0, 2, "ramp f5 above -16.03 (steep)")
net.describe(0, 3, "same ramp shifted by 1; u2-u3 = step 'f5 > -16.03' in [0,1]")

# --- Read-out: logit c0 = 0, logit c1 = 1.0*(S - 0.6) - 3*(1 - gate)
W1, b1 = net.W[1], net.b[1]
W1[1, 0], W1[1, 1] = 1.0, -1.0
W1[1, 2], W1[1, 3] = 3.0, -3.0
b1[1] = -1.0 * 0.6 - 3.0
net.save()
