"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

F1, F2, F3 = lib.feat("f1"), lib.feat("f2"), lib.feat("f3")
net = lib.Net([3, 2], act="relu")

# ---- layer 1: detectors ----
# u0,u1: near-step "f2 < 11.1" (low = u0 - u1, in [0,1])
k = 10.0
t2 = lib.z("f2", 11.1)
net.W[0][0, F2] = -k;  net.b[0][0] = k * t2
net.W[0][1, F2] = -k;  net.b[0][1] = k * t2 - 1.0
net.describe(0, 0, "f2 below 11.1, steep ramp (step = u0 - u1)")
net.describe(0, 1, "f2 below 11.1, ramp shifted by 1 (caps u0 into a 0/1 step)")
# u2: f3 high relative to what f1 predicts (f1~f3 r=0.825): r3 = z3 - 0.825 z1, ramp above 0.25
net.W[0][2, F3] = 1.0; net.W[0][2, F1] = -0.825; net.b[0][2] = -0.25
net.describe(0, 2, "excess f3 over f1-trend (z3 - 0.825 z1) above 0.25")

# ---- layer 2: gates ----
# v0 = relu(2.5*u2 - 5*(1 - low))  : excess-f3 ramp, only when f2 is low
net.W[1][0] = [5.0, -5.0, 2.5]; net.b[1][0] = -5.0
net.describe(1, 0, "AND: f2 low AND f3 above its f1-trend (graded)")
# v1 = low f2 step
net.W[1][1] = [1.0, -1.0, 0.0]; net.b[1][1] = 0.0
net.describe(1, 1, "f2 low (0/1)")

# ---- read-out: c1 - c0 = 2.5 - 1.9*low - v0 ----
net.W[2][0] = [1.0, 1.9]; net.b[2][0] = 0.0   # c0
net.W[2][1] = [0.0, 0.0]; net.b[2][1] = 2.5   # c1
net.save()
