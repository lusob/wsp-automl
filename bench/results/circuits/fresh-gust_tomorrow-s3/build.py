"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
S = lib.per_raw("abs_latitude", 1.0)  # 1 per raw degree -> ramps of width 1 degree

# Latitude band 30-37 deg built from two 1-degree-wide steps.
lib.hinge(net, 0, 0, "abs_latitude", 30, scale=S)
lib.hinge(net, 0, 1, "abs_latitude", 31, scale=S)
lib.hinge(net, 0, 2, "abs_latitude", 37, scale=S)
lib.hinge(net, 0, 3, "abs_latitude", 38, scale=S)
net.describe(0, 0, "ramp above 30 deg latitude")
net.describe(0, 1, "ramp above 31 deg (u0-u1 = step 'lat > 30')")
net.describe(0, 2, "ramp above 37 deg latitude")
net.describe(0, 3, "ramp above 38 deg (u2-u3 = step 'lat > 37')")

# band = (lat>30) - (lat>37), in [0,1]
band = np.array([1.0, -1.0, -1.0, 1.0])
# Read-out: calm logit 0; windy logit = log-odds outside band (3/19) + jump to inside (7/3)
W_BAND = 2.7
net.W[1][1, 0:4] = W_BAND * band
net.b[1][1] = -1.85

# Frontal passage: |24h pressure change| > 5 hPa, as two 1-hPa-wide steps per side.
P = lib.per_raw("pressure_change_24h_hpa", 1.0)
lib.hinge(net, 0, 4, "pressure_change_24h_hpa", 5, scale=P)
lib.hinge(net, 0, 5, "pressure_change_24h_hpa", 6, scale=P)
lib.hinge(net, 0, 6, "pressure_change_24h_hpa", -5, scale=P, above=False)
lib.hinge(net, 0, 7, "pressure_change_24h_hpa", -6, scale=P, above=False)
net.describe(0, 4, "ramp: pressure rising more than 5 hPa/24h")
net.describe(0, 5, "ramp: rising > 6 hPa (u4-u5 = step 'dP > +5')")
net.describe(0, 6, "ramp: pressure falling more than 5 hPa/24h")
net.describe(0, 7, "ramp: falling > 6 hPa (u6-u7 = step 'dP < -5')")
W_FRONT = 3.0
net.W[1][1, 4:8] = W_FRONT * np.array([1.0, -1.0, 1.0, -1.0])
net.save()
