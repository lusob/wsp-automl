"""build.py — hand-written 'approaching cold front' detector.

Five soft step detectors (sigmoid) for the classic pre-frontal warm-sector signature:
low pressure, falling pressure, a hot day, mid-latitudes, strong wind.
Their sum is a 'front score' S in [0,5]; cooler logit = K*(S - T).
"""
import numpy as np
import lib

net = lib.Net([5], act="sigmoid")

# unit, feature, raw threshold, scale (per std), above?, description
units = [
    (0, "pressure_msl_hpa", 1013.5, 4, False, "low sea-level pressure (< ~1013.5 hPa): trough/low nearby"),
    (1, "pressure_change_24h_hpa", -1.5, 6, False, "pressure falling (< ~-1.5 hPa/24h): system approaching"),
    (2, "temp_max_c", 25.5, 5, True, "hot day (Tmax > ~25.5 C): warm air mass with room to cool"),
    (3, "abs_latitude", 25.0, 5, True, "mid-latitudes (|lat| > ~25): fronts exist (not tropics)"),
    (4, "wind_max_kmh", 15.0, 4, True, "windy (max wind > ~15 km/h): strong pressure gradient"),
]
for u, f, t, s, above, text in units:
    lib.hinge(net, 0, u, f, t, scale=s, above=above)
    net.describe(0, u, text)

K, T = 5.0, 4.25
net.W[1][0, :] = K          # cooler logit = K * (S - T)
net.b[1][0] = -K * T
net.W[1][1, :] = 0.0        # 'not' logit = 0 (reference)
net.b[1][1] = 0.0

net.save()
