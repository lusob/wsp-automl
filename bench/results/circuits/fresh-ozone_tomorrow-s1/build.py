"""build.py — hand-written ozone exceedance circuit.

Score S (positive -> 'high') in raw units:
  S = 0.05*(ozone_clipped - 100) + 0.4*(T_tomorrow - 25) - 0.2*(wind - 15) - (humidity - 70)/15 - 0.2
Ozone is clipped to [20, 200] so a single extreme reading cannot dominate the logits.
Each hidden unit is a raw-unit ramp (slope 1 per raw unit), so read-out weights are raw slopes.
"""
import numpy as np
import lib

net = lib.Net([5], act="relu")
one = lambda name: lib.per_raw(name, 1.0)  # z-scale giving slope 1 per raw unit

lib.hinge(net, 0, 0, "ozone_max_today", 20, scale=one("ozone_max_today"))
net.describe(0, 0, "ozone today above 20 ug/m3 (raw ug/m3) - persistence")
lib.hinge(net, 0, 1, "ozone_max_today", 200, scale=one("ozone_max_today"))
net.describe(0, 1, "ozone today above 200 (subtracted -> caps persistence term at 200)")
lib.hinge(net, 0, 2, "temp_max_tomorrow_c", 5, scale=one("temp_max_tomorrow_c"))
net.describe(0, 2, "tomorrow max temp above 5 C (raw C) - photochemistry heat")
lib.hinge(net, 0, 3, "wind_max_tomorrow_kmh", 30, scale=one("wind_max_tomorrow_kmh"), above=False)
net.describe(0, 3, "calmness: 30 - tomorrow max wind (km/h) - stagnation")
lib.hinge(net, 0, 4, "humidity_tomorrow_pct", 100, scale=one("humidity_tomorrow_pct"), above=False)
net.describe(0, 4, "dryness: 100 - tomorrow humidity (%) - clear dry air")

# read-out: logit_high = S, logit_ok = 0
w = np.zeros(5)
w[0], w[1] = 0.05, -0.05
w[2] = 0.4
w[3] = 0.2
w[4] = 1 / 15
# constants: 0.05*(-80) + 0.4*(-20) + 0.2*(-15) + (-30/15) = -4 - 8 - 3 - 2 = -17 ; offset -0.2
net.W[1][0] = w
net.b[1][0] = -17.2
net.W[1][1] = 0.0
net.b[1][1] = 0.0
net.save()
