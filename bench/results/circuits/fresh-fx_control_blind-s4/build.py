"""build.py — hand-written additive evidence score (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([8], act="relu")

# Units 0/1: linear evidence score for c1, passed through a relu pair.
# Weights are rounded by hand from the class mean gaps in z units.
# f4 has no gap of its own but moves with f5 inside each class, so it corrects f5.
score = {"f5": 1.2, "f2": 1.0, "f4": -0.4, "f6": -0.2}
for name, w in score.items():
    net.W[0][0, lib.feat(name)] = w
    net.W[0][1, lib.feat(name)] = -w
net.describe(0, 0, "evidence for c1: high f5, high f2, lowish f4, slightly low f6")
net.describe(0, 1, "evidence for c0: the same score, negative side")

# Units 2/3: V shape in f1 around its middle level (c1 rate by level: .62 .43 .25 .60 1.0)
lib.hinge(net, 0, 2, "f1", 12.7755, scale=1.0, above=True)
lib.hinge(net, 0, 3, "f1", 12.7755, scale=1.0, above=False)
net.describe(0, 2, "f1 above its middle level 12.78 (rises 1 per std)")
net.describe(0, 3, "f1 below its middle level 12.78 (rises 1 per std)")

# Units 4-7: f3 outside its usual range 42..48 speaks for c0 (6 of 7 such rows).
# Each side is a ramp minus a second ramp one std further out, so it saturates at 1.
F3_STD = lib.raw("f3", 1.0) - lib.raw("f3", 0.0)
lib.hinge(net, 0, 4, "f3", 48.0, above=True)
lib.hinge(net, 0, 5, "f3", 48.0 + F3_STD, above=True)
lib.hinge(net, 0, 6, "f3", 42.0, above=False)
lib.hinge(net, 0, 7, "f3", 42.0 - F3_STD, above=False)
net.describe(0, 4, "f3 unusually high (above 48)")
net.describe(0, 5, "cap for unit 4, one std further out")
net.describe(0, 6, "f3 unusually low (below 42)")
net.describe(0, 7, "cap for unit 6, one std further out")

# Read-out: margin = logit(c1) - logit(c0)
margin = np.array([1.4, -1.4, 1.2, 0.8, -1.2, 1.2, -1.2, 1.2])
# The V adds about +0.75 on average and the f3 penalty removes about 0.15;
# the bias takes both back out.
bias = np.log(17 / 15) - 0.75 + 0.15
net.W[1][1], net.W[1][0] = margin / 2, -margin / 2
net.b[1][:] = [-bias / 2, bias / 2]
net.save()
