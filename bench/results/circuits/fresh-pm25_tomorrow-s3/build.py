"""build.py — hand-written circuit: PM2.5 persistence minus tomorrow's washout."""
import numpy as np
import lib

net = lib.Net([5], act="relu")
P = "pm25_today"

# Layer 1: piecewise-linear pieces of today's PM2.5 (slope 1 per ug/m3 each) + washout detectors.
lib.hinge(net, 0, 0, P, 5.0, scale=lib.per_raw(P, 1))
net.describe(0, 0, "pm25_today above 5 ug/m3 (1 per ug)")
lib.hinge(net, 0, 1, P, 14.0, scale=lib.per_raw(P, 1))
net.describe(0, 1, "pm25_today above 14 ug/m3 (1 per ug) - flattens slope past the decision point")
lib.hinge(net, 0, 2, P, 40.0, scale=lib.per_raw(P, 1))
net.describe(0, 2, "pm25_today above 40 ug/m3 (1 per ug) - saturates the persistence score")
lib.hinge(net, 0, 3, "precip_tomorrow_mm", 12.0, scale=lib.per_raw("precip_tomorrow_mm", 1))
net.describe(0, 3, "tomorrow's rain above 12 mm (1 per mm) - wet deposition washout")
lib.hinge(net, 0, 4, "wind_max_tomorrow_kmh", 18.0, scale=lib.per_raw("wind_max_tomorrow_kmh", 1))
net.describe(0, 4, "tomorrow's max wind above 18 km/h (1 per km/h) - ventilation/dispersion")

# Read-out: d = logit(high) - logit(ok).
#   persistence: slope 0.4/ug on 5..14 (zero at 14), 0.15/ug on 14..40, flat above 40
#   washout:     -0.15 per mm of rain above 12, -0.10 per km/h of wind above 18
w = np.array([0.4, -0.25, -0.15, -0.15, -0.10])
net.W[1][0, :] = w / 2
net.W[1][1, :] = -w / 2
net.b[1][0] = -3.6 / 2
net.b[1][1] = 3.6 / 2
net.save()
