"""build.py — hand-written circuit: gust persistence + pressure modifiers."""
import numpy as np
import lib

net = lib.Net([6], act="relu")
G = "gusts_max_today_kmh"
gs = lib.per_raw(G, 1.0)  # scale giving 1 unit per raw km/h

# u0/u1: today's gusts as a signed ramp around 35 km/h (persistence of the wind regime)
lib.hinge(net, 0, 0, G, 35.1, scale=gs, above=True)
net.describe(0, 0, "km/h of today's gust above 35.1")
lib.hinge(net, 0, 1, G, 35.1, scale=gs, above=False)
net.describe(0, 1, "km/h of today's gust below 35.1")
# u2: floor -- below 25 km/h gusts, extra calmness adds no more evidence (caps confidence)
lib.hinge(net, 0, 2, G, 25.0, scale=gs, above=False)
net.describe(0, 2, "km/h of today's gust below 25 (used to flatten the calm side)")
# u3: very low sea-level pressure (tropical cyclone / deep low)
lib.hinge(net, 0, 3, "pressure_msl_hpa", 1004.0, scale=lib.per_raw("pressure_msl_hpa", 1.0), above=False)
net.describe(0, 3, "hPa of MSL pressure below 1004 (deep low / cyclone)")
# u4: strong 24h pressure rise (post-frontal high building in -> winds ease)
lib.hinge(net, 0, 4, "pressure_change_24h_hpa", 3.0, scale=lib.per_raw("pressure_change_24h_hpa", 1.0), above=True)
net.describe(0, 4, "hPa of 24h pressure rise beyond +3 (high building in)")

# u5: ceiling -- beyond 45 km/h gusts, confidence stops growing
lib.hinge(net, 0, 5, G, 45.0, scale=gs, above=True)
net.describe(0, 5, "km/h of today's gust above 45 (used to flatten the windy side)")

# read-out: logit(windy) - logit(calm)
k = 0.3
w = np.array([k, -k, k, 0.5, -0.6, -k])
net.W[1][1] = w / 2
net.W[1][0] = -w / 2
net.b[1][:] = 0.0
net.save()
