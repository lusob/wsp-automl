"""build.py — hand-written network: gust persistence + weak seasonal term."""
import numpy as np
import lib

net = lib.Net([3], act="relu")
G = "gusts_max_today_kmh"
gstd = lib.spec["features"][lib.feat(G)]["std"]
mstd = lib.spec["features"][lib.feat("month")]["std"]

# u0: gust ramp above 25 km/h, 1 unit per 10 km/h
lib.hinge(net, 0, 0, G, 25.0, scale=gstd / 10.0)
net.describe(0, 0, "today's max gust above 25 km/h, +1 per 10 km/h")
# u1: same ramp above 50 km/h; subtracted to saturate the gust evidence (storms often pass)
lib.hinge(net, 0, 1, G, 50.0, scale=gstd / 10.0)
net.describe(0, 1, "today's max gust above 50 km/h (saturation of u0)")
# u2: month ramp above June, 1 per month (autumn storm season builds)
lib.hinge(net, 0, 2, "month", 6.0, scale=mstd)
net.describe(0, 2, "months since June (season ramp)")

# read-out: logit[windy] - logit[calm] = 1.2*(u0-u1) + 0.2*u2 + b
a, m = 1.2, 0.2
net.W[1][1, 0] = a
net.W[1][1, 1] = -a
net.W[1][1, 2] = m
# crossing at gust = 40 km/h for a September day: a*1.5 + m*3 + b = 0
net.b[1][1] = -(a * 1.5 + m * 3.0)
net.b[1][0] = 0.0
net.save()
