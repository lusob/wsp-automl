"""build.py — three soft rules, hand-set, added up as log-odds evidence for c1."""
import lib

net = lib.Net([4], act="sigmoid")

# detectors (sigmoid => soft steps in [0, 1])
lib.hinge(net, 0, 0, "f1", 10.57, scale=10, above=False)
net.describe(0, 0, "f1 at its lowest level (< 10.57)")
lib.hinge(net, 0, 1, "f4", -40.55, scale=40, above=False)
net.describe(0, 1, "f4 low (< -40.55)")
lib.hinge(net, 0, 2, "f2", 15.54, scale=25)
net.describe(0, 2, "f2 above 15.54 (lower edge of the middle band)")
lib.hinge(net, 0, 3, "f2", 16.31, scale=25)
net.describe(0, 3, "f2 above 16.31 (upper edge of the middle band)")

# evidence for c1 in log-odds; split symmetrically over the two logits
bias = -1.0
evidence = [1.4, 1.6, 1.2, -1.2]
for u, w in enumerate(evidence):
    net.W[1][1, u] = w / 2
    net.W[1][0, u] = -w / 2
net.b[1][1] = bias / 2
net.b[1][0] = -bias / 2

net.save()
