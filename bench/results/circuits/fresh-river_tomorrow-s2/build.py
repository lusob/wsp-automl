"""build.py — hand-written river-rise scorecard: sigmoid soft steps + log-odds read-out."""
import numpy as np
import lib

D1, D3 = "discharge_change_1d_pct", "discharge_change_3d_pct"
P0, P1, P3 = "precip_today_mm", "precip_tomorrow_mm", "precip_last3d_mm"
Q = "discharge_today_m3s"

# (feature, raw threshold, raw softness, above?, log-odds contribution to "rising", description)
UNITS = [
    (D1, 3.0, 1.5, True, +1.8, "already rising: 1d change above ~3% (momentum)"),
    (D1, 30.0, 8.0, True, +0.6, "rising strongly: 1d change above ~30%"),
    (D1, -3.0, 1.5, False, -1.0, "in recession: 1d change below ~-3%"),
    (P1, 2.5, 0.8, True, +1.5, "meaningful rain tomorrow (> ~2.5 mm)"),
    (P1, 10.0, 2.0, True, +1.0, "heavy rain tomorrow (> ~10 mm)"),
    (P0, 4.0, 1.2, True, +1.2, "meaningful rain today (> ~4 mm), runoff arrives tomorrow"),
    (P0, 15.0, 3.0, True, +1.2, "heavy rain today (> ~15 mm)"),
    (P3, 10.0, 3.0, True, +0.7, "wet catchment: > ~10 mm over the last 3 days"),
    (Q, 1500.0, 200.0, True, -0.7, "very large river: daily relative changes are small"),
]
BIAS = -2.5  # dry, steady river: rising is unlikely

net = lib.Net([len(UNITS) + 1], act="sigmoid")
for u, (name, thr, soft, above, w, text) in enumerate(UNITS):
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, 1.0 / soft), above=above)
    net.W[1][1, u] = +w / 2
    net.W[1][0, u] = -w / 2
    net.describe(0, u, text)

# Spent flood wave: most of the 3-day rise happened before today, (d3 - d1) > ~35 points -> receding.
u, thr, soft, w = len(UNITS), 35.0, 6.0, -2.5
net.W[0][u, lib.feat(D3)] = lib.per_raw(D3, 1.0 / soft)
net.W[0][u, lib.feat(D1)] = lib.per_raw(D1, -1.0 / soft)
# z = 0 is the raw mean, so the bias is the score at the raw means: (mean_d3 - mean_d1 - thr) / soft
net.b[0][u] = (lib.raw(D3, 0.0) - lib.raw(D1, 0.0) - thr) / soft
net.W[1][1, u] = +w / 2
net.W[1][0, u] = -w / 2
net.describe(0, u, "spent flood wave: 3d change exceeds 1d change by > ~35 points (rise came earlier)")

net.b[1][:] = [-BIAS / 2, BIAS / 2]
net.save()
