"""build.py — hand-written rain-tomorrow circuit (sigmoid step detectors + additive vote)."""
import numpy as np
import lib

net = lib.Net([5], act="sigmoid")


def step(u, col, thr, k_raw, above=True):
    """Sigmoid step on `col` at raw threshold `thr`; k_raw = steepness per raw unit."""
    lib.hinge(net, 0, u, col, thr, scale=lib.per_raw(col, k_raw), above=above)


# Layer 1: soft binary detectors in [0, 1]
step(0, "precip_hours_today", 2.5, 3.0)                 # raining today (persistence)
net.describe(0, 0, "WET: it rained >= ~3 hours today")
step(1, "cloud_cover_pct", 70, 0.5)                     # overcast sky
net.describe(0, 1, "CLOUDY: mean cloud cover above ~70%")
step(2, "dew_point_c", 19.5, 2.0)                       # tropical moist air mass -> convective showers
net.describe(0, 2, "TROPICAL: dew point above ~19.5 C (moist, convective air)")
step(3, "pressure_change_24h_hpa", -2.0, 2.0, above=False)  # falling barometer
net.describe(0, 3, "FALLING: pressure dropped more than ~2 hPa in 24 h")
step(4, "pressure_msl_hpa", 1030, 1.0)                  # strong anticyclone
net.describe(0, 4, "HIGH: sea-level pressure above ~1030 hPa (anticyclone)")

# Read-out: rain score = -3 + 2*WET + 2*CLOUDY + 4*TROPICAL + 1.5*FALLING - 2*HIGH
# (WET AND CLOUDY needed to clear the -3 bias; TROPICAL alone clears it -> OR)
# logit(rain) - logit(dry) = 0.75 * score (temperature keeps confidence moderate)
T = 0.75
w = T * np.array([2.0, 2.0, 4.0, 1.5, -2.0])
bias = T * -3.0
net.W[1][1] = w / 2
net.b[1][1] = bias / 2
net.W[1][0] = -w / 2
net.b[1][0] = -bias / 2

net.save()
