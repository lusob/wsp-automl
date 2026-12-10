"""build.py — hand-written network: f9 threshold rule, softened, plus weak f4/f1 support."""
import numpy as np
import lib

net = lib.Net([6], act="relu")

T = 8.376          # midpoint of the gap between highest c1 f9 (8.318) and lowest c0 f9 (8.434)
KNEE = 0.5         # in std of f9: steep inside +-KNEE of T, gentle beyond
STEEP, GENTLE = 5.0, 1.0
kn_raw = KNEE * (lib.raw("f9", 1.0) - lib.raw("f9", 0.0))

lib.hinge(net, 0, 0, "f9", T)
net.describe(0, 0, "f9 above 8.376: evidence for c0")
lib.hinge(net, 0, 1, "f9", T, above=False)
net.describe(0, 1, "f9 below 8.376: evidence for c1")
lib.hinge(net, 0, 2, "f9", T + kn_raw)
net.describe(0, 2, "f9 well above threshold: flattens the c0 evidence")
lib.hinge(net, 0, 3, "f9", T - kn_raw, above=False)
net.describe(0, 3, "f9 well below threshold: flattens the c1 evidence")

# weak linear support score (high f4, high f1 -> c0), passed through as a relu pair
for u, s in ((4, 1.0), (5, -1.0)):
    net.W[0][u, lib.feat("f4")] = s * 0.2
    net.W[0][u, lib.feat("f1")] = s * 0.1
net.describe(0, 4, "support score 0.2*f4 + 0.1*f1 (z units), positive part: c0")
net.describe(0, 5, "support score 0.2*f4 + 0.1*f1 (z units), negative part: c1")

# margin = logit(c0) - logit(c1), split evenly over the two outputs
margin = np.array([STEEP, -STEEP, -(STEEP - GENTLE), STEEP - GENTLE, 1.0, -1.0])
net.W[1][0] = margin / 2
net.W[1][1] = -margin / 2
net.save()
