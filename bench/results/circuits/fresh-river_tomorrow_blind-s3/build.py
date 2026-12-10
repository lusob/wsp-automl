"""build.py — hand-written "deficit" score: low f7 / f10 / f1 => c0, otherwise c1."""
import numpy as np
import lib

net = lib.Net([5, 2], act="relu")

# Layer 1: deficits (in std units) below the normal plateau, plus a capped "f1 high" guard
lib.hinge(net, 0, 0, "f7", -24.5, above=False)
net.describe(0, 0, "f7 deficit below -24.5 (per std)")
lib.hinge(net, 0, 1, "f10", 8.0, above=False)
net.describe(0, 1, "f10 deficit below 8.0 (per std)")
lib.hinge(net, 0, 2, "f1", 44.15, above=False)
net.describe(0, 2, "f1 deficit below 44.15 (per std)")
lib.hinge(net, 0, 3, "f1", 44.20)
net.describe(0, 3, "f1 above 44.20 (protective)")
lib.hinge(net, 0, 4, "f1", 44.29)
net.describe(0, 4, "f1 above 44.29 (caps the protective effect)")

# Layer 2: total risk of c0, and its excess over CAP so the risk saturates
CAP = 4.0
risk = np.array([1.3, 1.0, 2.0, -4.0, 4.0])
net.W[1][0] = risk
net.describe(1, 0, "c0 risk = 1.3*f7 deficit + f10 deficit + 2*f1 deficit - f1-high guard")
net.W[1][1] = risk
net.b[1][1] = -CAP
net.describe(1, 1, "risk in excess of 4 (subtracted, so the risk saturates)")

# Read-out: margin (c1 - c0) = BASE - min(risk, CAP), split evenly over the two logits
BASE = 1.7
net.W[2][1] = [-0.5, 0.5]
net.W[2][0] = [0.5, -0.5]
net.b[2][:] = [-BASE / 2, BASE / 2]
net.save()
