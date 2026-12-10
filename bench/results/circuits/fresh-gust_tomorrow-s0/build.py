"""build.py — hand-written storm-risk circuit.

Risk score (z units):  s = z_gust + z_humidity - z_pressure_change
  - persistence: gusty today -> gusty tomorrow
  - moist air (fronts / convection) -> windier
  - falling pressure (approaching low) -> windier
windy logit = K * (s - T), calm logit = 0.
"""
import numpy as np
import lib

net = lib.Net([6], act="relu")
W0, b0 = net.W[0], net.b[0]

g, h, p = lib.feat("gusts_max_today_kmh"), lib.feat("humidity_mean_pct"), lib.feat("pressure_change_24h_hpa")

# relu pairs pass each signed z-score through the hidden layer
pairs = [
    (g, "today's max gust"),
    (h, "mean humidity"),
    (p, "24h pressure change"),
]
for k, (j, name) in enumerate(pairs):
    W0[2 * k, j] = 1.0
    W0[2 * k + 1, j] = -1.0
    net.describe(0, 2 * k, f"{name} above its mean (z, relu)")
    net.describe(0, 2 * k + 1, f"{name} below its mean (z, relu)")

K, T = 1.2, 0.5
sign = {g: +1.0, h: +1.0, p: -1.0}  # direction of each feature in the risk score
W1, b1 = net.W[1], net.b[1]
for k, (j, _) in enumerate(pairs):
    W1[1, 2 * k] = K * sign[j]       # relu(z)  contributes +z
    W1[1, 2 * k + 1] = -K * sign[j]  # relu(-z) contributes -(-z) = +z
b1[1] = -K * T
b1[0] = 0.0

net.save()
