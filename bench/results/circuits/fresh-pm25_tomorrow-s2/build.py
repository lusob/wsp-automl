"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Rule: tomorrow's PM2.5 ~ today's PM2.5 (persistence), nudged by tomorrow's dispersion:
#   s = pm25_today + 0.5 * (15 - wind_max_tomorrow)   [ug/m3-equivalent]
#   "high" if s > 15.  Calm wind (<15 km/h) adds, windy days subtract.
# Logit difference (high - ok) = k*(s - 15), clipped to [-3, 3] with a relu pair.
K = 0.6          # logit per ug/m3 of effective PM2.5
CLIP = 3.0
W_WIND = -0.5    # ug/m3 per km/h of tomorrow's max wind

net = lib.Net([2], act="relu")
jp, jw = lib.feat("pm25_today"), lib.feat("wind_max_tomorrow_kmh")
fp, fw = lib.spec["features"][jp], lib.spec["features"][jw]

# linear score in z space: K*(pm25 - 15 + W_WIND*(wind - 15))
w = np.zeros(lib.N_IN)
w[jp] = K * fp["std"]
w[jw] = K * W_WIND * fw["std"]
b = K * (fp["mean"] - 15 + W_WIND * (fw["mean"] - 15))

net.W[0][0], net.b[0][0] = w, b + CLIP
net.W[0][1], net.b[0][1] = w, b - CLIP
net.describe(0, 0, "relu(score + 3): effective PM2.5 risk score (pm25 today + calm-wind bonus - 15), floored at -3")
net.describe(0, 1, "relu(score - 3): same score above +3, subtracted to cap confidence")

# out: high logit = u0 - u1 - 3 = clip(score, -3, 3); ok logit = 0
net.W[1][0] = [1.0, -1.0]
net.b[1][0] = -CLIP
net.b[1][1] = 0.0
net.save()
