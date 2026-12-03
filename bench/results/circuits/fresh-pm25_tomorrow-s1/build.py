"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Idea: PM2.5 is highly persistent day to day, so tomorrow > 15 is mostly "today > 15".
A saturating ramp of today's PM2.5 (10 -> 20 ug/m3, centred on the 15 guideline) carries
the decision; tomorrow's forecast wind nudges it (calm air traps pollution, strong wind
disperses it).
"""
import numpy as np
import lib

net = lib.Net([4], act="relu")
P = lib.per_raw("pm25_today", 1.0)          # z-weight giving slope 1 per ug/m3
Wd = lib.per_raw("wind_max_tomorrow_kmh", 1.0)  # z-weight giving slope 1 per km/h

# u0, u1: ramp pieces of today's PM2.5; (u0 - u1) rises 0 -> 10 between 10 and 20 ug/m3
lib.hinge(net, 0, 0, "pm25_today", 10.0, scale=P)
lib.hinge(net, 0, 1, "pm25_today", 20.0, scale=P)
net.describe(0, 0, "pm25_today above 10 ug/m3 (1 per ug/m3)")
net.describe(0, 1, "pm25_today above 20 ug/m3 (1 per ug/m3) - caps the ramp")
# u2: calm tomorrow (wind below 12 km/h), u3: windy tomorrow (above 18 km/h)
lib.hinge(net, 0, 2, "wind_max_tomorrow_kmh", 12.0, scale=Wd, above=False)
lib.hinge(net, 0, 3, "wind_max_tomorrow_kmh", 18.0, scale=Wd, above=True)
net.describe(0, 2, "tomorrow's max wind below 12 km/h (km/h of calm) - stagnation")
net.describe(0, 3, "tomorrow's max wind above 18 km/h (km/h of excess) - dispersion")

# Read-out: D = high-vs-ok score; high logit = D/2, ok logit = -D/2
# D = 0.8*(u0 - u1) - 4  (-4 at <=10, 0 at 15, +4 at >=20)  + 0.15*calm - 0.15*windy
d = np.array([0.8, -0.8, 0.15, -0.15])
net.W[1][0] = d / 2
net.W[1][1] = -d / 2
net.b[1][0] = -4.0 / 2
net.b[1][1] = 4.0 / 2
net.save()
