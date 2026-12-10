"""build.py — hand-written evidence model: f1 (backed by f4) decides, low f9 / high f2 override to c1."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
margin = np.zeros(8)  # contribution of each unit to (logit c1 - logit c0)


def ramp(u, name, start, end, weight, text):
    """Units u, u+1: piecewise-linear evidence, 0 at raw `start`, `weight` at raw `end`, flat beyond both."""
    above = end > start
    scale = 1.0 / abs(lib.z(name, end) - lib.z(name, start))
    lib.hinge(net, 0, u, name, start, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, name, end, scale=scale, above=above)
    margin[u], margin[u + 1] = weight, -weight
    net.describe(0, u, f"{text}: ramp starting at {name}={start}")
    net.describe(0, u + 1, f"{text}: cancels the ramp beyond {name}={end} (saturation)")


ramp(0, "f1", 44.16, 44.20, 3.2, "f1 high -> c1")
ramp(2, "f9", 9.60, 9.20, 2.8, "f9 low -> c1")
ramp(4, "f2", 45.10, 45.35, 2.5, "f2 high -> c1")
ramp(6, "f4", 19.70, 18.70, -0.5, "f4 low -> c0 (weak support for f1)")

BIAS = -1.2  # no c1 evidence at all: leans c0 (7 of 9 such rows)
net.W[1][1], net.W[1][0] = margin / 2, -margin / 2
net.b[1][1], net.b[1][0] = BIAS / 2, -BIAS / 2
net.save()
