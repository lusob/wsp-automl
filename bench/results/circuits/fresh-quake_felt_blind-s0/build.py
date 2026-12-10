"""build.py — hand-written circuit: c0 = (f1 high AND f8 high AND f5 not low) OR (f6 extreme)."""
import lib

net = lib.Net([5, 2], act="relu")

# Layer 1: shortfalls from the "c0 zone", in std units
lib.hinge(net, 0, 0, "f1", 13.1, above=False)
net.describe(0, 0, "f1 shortfall below 13.1")
lib.hinge(net, 0, 1, "f8", -5.4, above=False)
net.describe(0, 1, "f8 shortfall below -5.4")
lib.hinge(net, 0, 2, "f5", 18.0, above=False)
net.describe(0, 2, "f5 shortfall below 18.0")
lib.hinge(net, 0, 3, "f7", -31.3, above=True)
net.describe(0, 3, "f7 excess above -31.3")
lib.hinge(net, 0, 4, "f6", 26.6, above=True)
net.describe(0, 4, "f6 unusually high (above 26.6)")

# Layer 2, unit 0: soft AND, 1 when there is no shortfall and fading to 0
net.W[1][0, 0] = -2.0
net.W[1][0, 1] = -2.0
net.W[1][0, 2] = -0.7
net.W[1][0, 3] = -0.6   # weak evidence, so a gentle slope
net.b[1][0] = 1.0
net.describe(1, 0, "AND: f1 high, f8 high, f5 not low, f7 preferably not high")

# Layer 2, unit 1: pass the f6 alarm through
net.W[1][1, 4] = 1.0
net.describe(1, 1, "f6 alarm (pass-through)")

# Read-out: logit(c0) - logit(c1) = -2.5 + 4*AND + 2*alarm, split evenly over the classes
net.W[2][0] = [2.0, 1.0]
net.W[2][1] = [-2.0, -1.0]
net.b[2][:] = [-1.25, 1.25]

net.save()
