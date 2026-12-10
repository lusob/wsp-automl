"""build.py — hand-written cold-front detector (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([3], act="relu")
W, b = net.W[0], net.b[0]
f = lib.feat

# Unit 0: frontal-passage risk score, all weights in z units (per std), domain-chosen signs.
#   falling pressure (pre-frontal trough), today's warm jump (warm sector), cloud, wind,
#   later season (stronger fronts), low absolute pressure, low sunshine.
risk = {
    "pressure_change_24h_hpa": -0.8,
    "temp_max_change_24h_c": 0.8,
    "cloud_cover_pct": 0.8,
    "wind_max_kmh": 1.0,
    "month": 0.6,
    "pressure_msl_hpa": -0.5,
    "solar_radiation_mj_m2": -0.3,
}
for name, w in risk.items():
    W[0, f(name)] = w
b[0] = -1.5  # unit is zero for ordinary days (score <= 1.5), ramps up beyond
net.describe(0, 0, "cold-front risk score above 1.5: falling/low pressure, warm jump today, cloud, wind, late season, little sun")

# Units 1-2: tropics step (|lat| < ~15 -> 1, |lat| > 15 -> 0), built as relu(a) - relu(a-1).
k = 3.7  # saturates by |lat| = 10
lib.hinge(net, 0, 1, "abs_latitude", 15.0, scale=k, above=False)
lib.hinge(net, 0, 2, "abs_latitude", 15.0 - 18.42 / k, scale=k, above=False)
net.describe(0, 1, "tropics ramp: grows as |lat| drops below 15")
net.describe(0, 2, "tropics ramp offset (subtracted to clip the step at 1)")

# Read-out: logit(cooler) - logit(not) = -2.5 + 2*risk - 3*tropics. Zero crossing at score 2.75.
Wo, bo = net.W[1], net.b[1]
Wo[0, 0] = 1.0
Wo[1, 0] = -1.0
Wo[0, 1], Wo[0, 2] = -1.5, 1.5
Wo[1, 1], Wo[1, 2] = 1.5, -1.5
bo[0], bo[1] = -1.25, 1.25
net.save()
