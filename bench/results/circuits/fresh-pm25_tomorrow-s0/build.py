"""build.py — hand-written network: PM2.5 persistence score + wind dispersion + NO2 adjustment.

d = score in favour of `high` (tomorrow PM2.5 > 15), in raw units:
  d = K * [ 0.5*(clamp(pm25, 8, 18) - 13) + 0.1*(clamp(pm25, 18, 48) - 18)
            - 0.12*(wind_tomorrow - 15) + 0.02*(no2 - 15) ]
logit_high = d/2, logit_ok = -d/2.
"""
import numpy as np
import lib

net = lib.Net([7], act="relu")

def unit_raw(u, name, thr, above=True):
    # relu unit that rises 1 per raw unit of `name` past `thr`
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0), above=above)

unit_raw(0, "pm25_today", 8)
unit_raw(1, "pm25_today", 18)
unit_raw(2, "pm25_today", 48)
unit_raw(3, "wind_max_tomorrow_kmh", 15, above=True)
unit_raw(4, "wind_max_tomorrow_kmh", 15, above=False)
unit_raw(5, "no2_today", 15, above=True)
unit_raw(6, "no2_today", 15, above=False)

net.describe(0, 0, "PM2.5 today above 8 ug/m3 (1 per ug)")
net.describe(0, 1, "PM2.5 today above 18 ug/m3 (flattens the steep 8-18 zone)")
net.describe(0, 2, "PM2.5 today above 48 ug/m3 (saturates the score)")
net.describe(0, 3, "tomorrow max wind above 15 km/h (dispersion -> ok)")
net.describe(0, 4, "tomorrow max wind below 15 km/h (stagnation -> high)")
net.describe(0, 5, "NO2 today above 15 ug/m3 (urban emissions -> high)")
net.describe(0, 6, "NO2 today below 15 ug/m3 (clean -> ok)")

K = 1.2
# score d (favouring high) as weights on hidden units, plus bias
w = np.array([0.5, -0.4, -0.1, -0.12, +0.12, +0.02, -0.02]) * K
bias = -2.5 * K  # from 0.5*(clamp - 13) with clamp = 8 + u0 - u1  -> 0.5*u0 - 0.5*u1 - 2.5

net.W[1][0, :] = w / 2      # high
net.b[1][0] = bias / 2
net.W[1][1, :] = -w / 2     # ok
net.b[1][1] = -bias / 2

net.save()
