"""build.py — hand-written network: one evidence score plus three tail hinges."""
import numpy as np
import lib

net = lib.Net([5], act="relu")

# Evidence for c0, per std of each feature. f10 has the largest class gap, so it leads;
# f1 is nearly a copy of f10 (r=0.95), so it only gets a small weight.
EVIDENCE = {"f10": 1.0, "f7": 0.7, "f9": 0.4, "f2": 0.35, "f6": 0.3, "f1": 0.3}
BIAS = 0.5   # cut sits a bit below the mean, since c0 is the more common class

for name, w in EVIDENCE.items():
    net.W[0][0, lib.feat(name)] = w
    net.W[0][1, lib.feat(name)] = -w
net.b[0][0], net.b[0][1] = BIAS, -BIAS
net.describe(0, 0, "evidence score positive: high f10/f7/f9/f2/f6/f1 -> c0")
net.describe(0, 1, "evidence score negative: low f10/f7/f9/f2/f6/f1 -> c1")

lib.hinge(net, 0, 2, "f10", -4.8, above=False)
net.describe(0, 2, "f10 below -4.8 -> c1")
lib.hinge(net, 0, 3, "f10", -1.5)
net.describe(0, 3, "f10 above -1.5 -> c0")
lib.hinge(net, 0, 4, "f9", 8.2, above=False)
net.describe(0, 4, "f9 below 8.2 -> c1")

# margin = logit(c0) - logit(c1), split evenly over the two logits
margin = np.array([1.4, -1.4, -1.5, 0.8, -0.5])
net.W[1][0] = margin / 2
net.W[1][1] = -margin / 2
net.save()
