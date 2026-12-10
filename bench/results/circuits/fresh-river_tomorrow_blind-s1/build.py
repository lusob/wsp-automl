"""build.py — hand-written network: two saturating 'c0' rules plus one mild 'c1' rule."""
import numpy as np
import lib

net = lib.Net([6], act="relu")
W0, b0 = net.W[0], net.b[0]


def ramp_pair(u, name, start, end, text):
    """Units u, u+1: (u) - (u+1) goes 0 -> 1 as `name` moves from start to end, then stays at 1."""
    scale = 1.0 / abs(lib.z(name, end) - lib.z(name, start))
    above = end > start
    lib.hinge(net, 0, u, name, start, scale=scale, above=above)
    lib.hinge(net, 0, u + 1, name, end, scale=scale, above=above)
    net.describe(0, u, f"{text}: ramp starting at {name}={start}")
    net.describe(0, u + 1, f"{text}: cap, cancels the ramp beyond {name}={end}")


# Rule A: low f4 -> c0 (midpoint ~19.68, between the two classes)
ramp_pair(0, "f4", 19.80, 19.55, "f4 low")
# Rule C: f4 comfortably high -> a bit more c1
ramp_pair(2, "f4", 19.80, 20.20, "f4 high")

# Rule B: joint score = (8 - f10) in std + 0.5 * z(f8); counts only above 0.6, capped 2.2 later
j10, j8 = lib.feat("f10"), lib.feat("f8")
for u, thr in ((4, 0.6), (5, 2.8)):
    W0[u, j10] = -1.0
    W0[u, j8] = 0.5
    b0[u] = lib.z("f10", 8.0) - thr
net.describe(0, 4, "f10 low together with f8 high: joint score above 0.6")
net.describe(0, 5, "f10 low / f8 high: cap, cancels the score beyond 2.8")

# Read-out: margin = logit(c1) - logit(c0), split evenly over the two logits
base = 2.2
margin = np.array([-4.6, 4.6, 0.8, -0.8, -2.5, 2.5])
net.W[1][1], net.W[1][0] = margin / 2, -margin / 2
net.b[1][1], net.b[1][0] = base / 2, -base / 2

net.save()
