"""build.py — hand-written network.

Rule: class c1 iff f4 is high (> ~16) AND f1 is not low (> ~43.6).
  - f4 is the dominant separator: every c1 row has f4 >= 16.3; 13/15 c0 rows have f4 <= 15.6.
  - f1 low (< 43.6) occurs only in c0 rows (4/4); it vetoes the two c0 rows with high f4.
Each condition is a bounded step built from a pair of relu hinges: step = relu(a) - relu(a - 1).
"""
import numpy as np
import lib

net = lib.Net([4], act="relu")

# f4 step: ramps 0 -> 1 between 15.6 and 16.3 (gap between c0 bulk and c1 minimum)
lo, hi = 15.6, 16.3
s = lib.spec["features"][lib.feat("f4")]["std"] / (hi - lo)
lib.hinge(net, 0, 0, "f4", lo, scale=s)
lib.hinge(net, 0, 1, "f4", hi, scale=s)
net.describe(0, 0, "f4 above 15.6 (ramp, reaches 1 at 16.3)")
net.describe(0, 1, "f4 above 16.3 (same slope; subtracted to cap the f4 step at 1)")

# f1 step: ramps 0 -> 1 between 43.5 and 43.65 (low f1 only seen in c0)
lo, hi = 43.5, 43.65
s = lib.spec["features"][lib.feat("f1")]["std"] / (hi - lo)
lib.hinge(net, 0, 2, "f1", lo, scale=s)
lib.hinge(net, 0, 3, "f1", hi, scale=s)
net.describe(0, 2, "f1 above 43.5 (ramp, reaches 1 at 43.65)")
net.describe(0, 3, "f1 above 43.65 (same slope; subtracted to cap the f1 step at 1)")

# Read-out: logit(c1) - logit(c0) = 5*A + 5*B - 7.5, with A = f4 high, B = f1 not low.
# both -> +2.5, one -> -2.5, none -> -7.5  (soft AND)
w = 5.0
net.W[1][1] = [w, -w, w, -w]
net.b[1][1] = -7.5
net.W[1][0] = 0.0
net.b[1][0] = 0.0

net.save()
