"""build.py — hand-written circuit.

Rule: c1 is only seen when f14 is low (below ~-30); within that region a high f1 (> ~10.7)
points back to c0. Each detector is a clipped ramp built from a relu pair (a - b in [0,1]).
"""
import numpy as np
import lib

net = lib.Net([6], act="relu")

# f14 low: ramp from 0 at f14=-29.05 to 1 at f14=-31.05 (width 2 raw units)
# unit0 = relu(s*(t0 - z)), unit1 = relu(s*(t0 - z) - 1); u0 - u1 = clip(...,0,1)
def low_ramp(u, name, start, width):
    j = lib.feat(name)
    s = lib.per_raw(name, 1.0 / width)          # weight per z so 1 raw unit -> 1/width
    t = lib.z(name, start)
    net.W[0][u, j] = -s; net.b[0][u] = s * t
    net.W[0][u + 1, j] = -s; net.b[0][u + 1] = s * t - 1.0

def high_ramp(u, name, start, width):
    j = lib.feat(name)
    s = lib.per_raw(name, 1.0 / width)
    t = lib.z(name, start)
    net.W[0][u, j] = s; net.b[0][u] = -s * t
    net.W[0][u + 1, j] = s; net.b[0][u + 1] = -s * t - 1.0

low_ramp(0, "f14", -29.05, 2.0)
net.describe(0, 0, "f14 below -29.05 (ramp, 0.5 per raw unit)")
net.describe(0, 1, "f14 below -31.05 (saturation partner: u0-u1 = 'f14 low' in [0,1])")
high_ramp(2, "f1", 10.24, 1.0)
net.describe(0, 2, "f1 above 10.24 (ramp, 1 per raw unit)")
net.describe(0, 3, "f1 above 11.24 (saturation partner: u2-u3 = 'f1 high' in [0,1])")

# f6 takes 5 discrete levels (12.5 .. 19.5); top level 19.46 leans c0. Step between 17.72 and 19.46.
high_ramp(4, "f6", 18.2, 0.8)
net.describe(0, 4, "f6 above 18.2 (steep ramp)")
net.describe(0, 5, "f6 above 19.0 (saturation partner: u4-u5 = 'f6 at top level' in [0,1])")

# read-out: d = logit_c1 - logit_c0 = -2 + 4*F14low - 4*F1high - 2.5*F6top
W = np.zeros((2, 6)); b = np.zeros(2)
W[1] = [4.0, -4.0, -4.0, 4.0, -2.5, 2.5]
b[1] = -2.0
net.W[1], net.b[1] = W, b
net.save()
