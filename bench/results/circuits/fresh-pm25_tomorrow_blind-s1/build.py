"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([6], act="relu")
W0, b0 = net.W[0], net.b[0]


def ramp_unit(u, name, thr, above):
    """unit = relu(raw - thr) (above) or relu(thr - raw), in raw units of the feature."""
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0), above=above)


# --- f10: main signal, saturating step centred at 7.75 (ramp 7.3 -> 8.2)
ramp_unit(0, "f10", 7.3, True)
ramp_unit(1, "f10", 8.2, True)
net.describe(0, 0, "f10 above 7.3 (raw units)")
net.describe(0, 1, "f10 above 8.2 (raw units); u0-u1 = f10 clipped to [7.3, 8.2]")

# --- f8: secondary signal, lower f8 -> c1, centred at class midpoint -41.75, clipped at +-6 raw
ramp_unit(2, "f8", -41.75, True)
ramp_unit(3, "f8", -41.75, False)
ramp_unit(4, "f8", -35.75, True)
ramp_unit(5, "f8", -47.75, False)
net.describe(0, 2, "f8 above -41.75 (c0 side)")
net.describe(0, 3, "f8 below -41.75 (c1 side)")
net.describe(0, 4, "f8 above -35.75 (cancels u2 beyond: clip)")
net.describe(0, 5, "f8 below -47.75 (cancels u3 beyond: clip)")

# --- read-out: D = logit(c1) - logit(c0)
A = 3.0            # f10 step contributes -3 .. +3
half = 0.9         # ramp width in raw f10
k8 = 0.15          # f8 contribution per raw unit (max +-0.9)
D = np.zeros(6)
D[0], D[1] = 2 * A / half, -2 * A / half
D[2], D[3], D[4], D[5] = -k8, k8, k8, -k8
bD = -A

net.W[1][1] = D / 2
net.W[1][0] = -D / 2
net.b[1][1] = bD / 2
net.b[1][0] = -bD / 2
net.save()
