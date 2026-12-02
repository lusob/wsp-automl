"""build.py — hand-written additive evidence score for class c0 vs c1."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
W, b = net.W[0], net.b[0]
F = lib.feat

# u0: f2 in {L0, L1} (the c0-heavy levels of f2)
W[0, F("f2=L0")] = 1; W[0, F("f2=L1")] = 1
net.describe(0, 0, "f2 is L0 or L1 (c0-leaning levels)")
# u1: f6 == L2 (100% c1 in train)
W[1, F("f6=L2")] = 1
net.describe(0, 1, "f6 is L2 (strongly c1)")
# u2: f14 in {L7, L0} (c0-heavy)
W[2, F("f14=L7")] = 1; W[2, F("f14=L0")] = 1
net.describe(0, 2, "f14 is L7 or L0 (c0-leaning)")
# u3: f14 == L1 (c1-heavy)
W[3, F("f14=L1")] = 1
net.describe(0, 3, "f14 is L1 (c1-leaning)")
# u4,u5: clipped step f11 > 4.6  (u4 - u5 in [0,1])
lib.hinge(net, 0, 4, "f11", 4.6, scale=8)
lib.hinge(net, 0, 5, "f11", 4.6, scale=8); b[5] -= 1
net.describe(0, 4, "f11 above 4.6 ramp (steep)")
net.describe(0, 5, "f11 ramp minus 1 (subtracted to clip step at 1)")
# u6,u7: clipped step f12 > 19.7
lib.hinge(net, 0, 6, "f12", 19.7, scale=8)
lib.hinge(net, 0, 7, "f12", 19.7, scale=8); b[7] -= 1
net.describe(0, 6, "f12 above 19.7 ramp (steep)")
net.describe(0, 7, "f12 ramp minus 1 (subtracted to clip step at 1)")

# read-out: logit_c0 = score, logit_c1 = 0
w = np.zeros(8)
w[0] = 1.5    # f2 L0/L1
w[1] = -2.0   # f6 L2
w[2] = 1.5    # f14 L7/L0
w[3] = -1.0   # f14 L1
w[4], w[5] = 1.0, -1.0   # f11 high
w[6], w[7] = 1.0, -1.0   # f12 high
net.W[1][0] = w
net.b[1][0] = -1.2   # prior toward c1
net.save()
