"""build.py — hand-written circuit: high f8 is evidence for c0, vetoed by raised f4 or low f7."""
import numpy as np
import lib

net = lib.Net([4], act="relu")

lib.hinge(net, 0, 0, "f8", -6.0)
net.describe(0, 0, "f8 above -6: main evidence for c0")
lib.hinge(net, 0, 1, "f4", -44.0)
net.describe(0, 1, "f4 above -44: veto, evidence for c1")
lib.hinge(net, 0, 2, "f7", -32.0, above=False)
net.describe(0, 2, "f7 below -32: veto, evidence for c1")
lib.hinge(net, 0, 3, "f1", 13.0)
net.describe(0, 3, "f1 above 13: mild support for c0")

# margin = logit(c0) - logit(c1), split evenly over the two logits
margin = np.array([7.0, -5.0, -2.0, 0.6])
prior = -3.0  # c0 is rare: without f8 evidence predict c1
net.W[1][0] = margin / 2
net.W[1][1] = -margin / 2
net.b[1][:] = [prior / 2, -prior / 2]

net.save()
