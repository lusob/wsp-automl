"""build.py — hand-written risk score: score = logit(c1) - logit(c0)."""
import numpy as np
import lib

net = lib.Net([7], act="relu")
W, b = net.W, net.b
f1, f3, f6, f9 = (lib.feat(n) for n in ("f1", "f3", "f6", "f9"))

# 0: mild general effect of f3
lib.hinge(net, 0, 0, "f3", -13.0)
net.describe(0, 0, "f3 above -13 (rises 1 per std): mild risk")

# 1,2: saturating step, 0 at f6=-33.5 and 1 at f6=-32.5 and beyond
s = 1.0 / (lib.z("f6", -32.5) - lib.z("f6", -33.5))
lib.hinge(net, 0, 1, "f6", -33.5, scale=s)
lib.hinge(net, 0, 2, "f6", -32.5, scale=s)
net.describe(0, 1, "f6 is at its high level (ramp -33.5 to -32.5): risk")
net.describe(0, 2, "cap for unit 1, so the f6 step saturates at 1")

# 3: rare level L0
W[0][3, lib.feat("f7=L0")] = 1.0
net.describe(0, 3, "f7 is L0: risk")

# 4: f3 > -9.5 AND f1 at its low level (f1 at its high level closes the gate)
W[0][4, f3] = 1.0
W[0][4, f1] = -2.0
b[0][4] = -lib.z("f3", -9.5) + 2.0 * lib.z("f1", 41.5547)
net.describe(0, 4, "f1 low AND f3 above -9.5: risk")

# 5: f3 > -12.5 AND f9 at its high level (f9 at its low level closes the gate)
W[0][5, f3] = 1.0
W[0][5, f9] = 1.5
b[0][5] = -lib.z("f3", -12.5) - 1.5 * lib.z("f9", 22.9469)
net.describe(0, 5, "f9 high AND f3 above -12.5: risk")

# 6: brake
lib.hinge(net, 0, 6, "f5", -29.9322)
net.describe(0, 6, "f5 above -29.9 (rises 1 per std): protective brake")

# Read-out: split the score symmetrically over the two logits
score = np.array([0.4, 2.8, -2.8, 2.4, 3.2, 3.5, -3.0])
bias = -2.2
W[1][1], b[1][1] = score / 2, bias / 2
W[1][0], b[1][0] = -score / 2, -bias / 2
net.save()
