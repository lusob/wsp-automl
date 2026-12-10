"""build.py — hand-written cold-front detector.

Idea (synoptic meteorology): tomorrow's max drops >=2 C when a front/trough is approaching a
mid/high-latitude site: pressure is falling today, the site is in the extratropics (fronts are
rare near the equator), and the air has not already cooled off today (the drop is still to come).
"""
import numpy as np
import lib

net = lib.Net([3, 1], act="sigmoid")
W0, b0 = net.W[0], net.b[0]


def step(unit, name, thr, width, above=True):
    """sigmoid step: ~0.88 at thr +/- 2*width on the 'on' side."""
    j = lib.feat(name)
    s = lib.per_raw(name, 1.0 / width)  # weight on z giving 1/width per raw unit
    sgn = 1.0 if above else -1.0
    W0[unit, j] = sgn * s
    b0[unit] = -sgn * s * lib.z(name, thr)


# Layer 1: three near-step detectors
step(0, "pressure_change_24h_hpa", -0.05, 0.025, above=False)
net.describe(0, 0, "pressure falling today (24h change < -0.05 hPa)")
step(1, "abs_latitude", 32.0, 1.0, above=True)
net.describe(0, 1, "extratropical site (|lat| > 32)")
step(2, "temp_max_change_24h_c", -2.0, 0.2, above=True)
net.describe(0, 2, "not already cooled today (tmax change > -2 C)")

# Layer 2: AND of the three detectors
net.W[1][0, :] = 6.0
net.b[1][0] = -15.0
net.describe(1, 0, "front approaching: falling pressure AND extratropical AND not yet cooled")

# Read-out: logit[cooler] - logit[not] = -3 + 4*h  (off: ~-3 -> p~5%; on: ~+0.8 -> p~69%)
net.W[2][0, 0] = 2.0
net.b[2][0] = -1.5
net.W[2][1, 0] = -2.0
net.b[2][1] = 1.5

net.save()
