"""build.py — hand-written rain-tomorrow circuit.

Score D = logit(rain) - logit(dry), built from raw-unit rules:
  D = -1.5 + 0.25*min(rain_hours_today, 12)          (persistence of wet weather)
          + 0.03*(cloud% - 35) + 0.04*(humidity% - 65) (moist, overcast air mass;
                                                         slopes halved below the mean)
          - 0.15*max(pressure - 1015, 0)               (anticyclone -> fair weather)
Output logits: dry = -D/2, rain = +D/2.
"""
import numpy as np
import lib

net = lib.Net([7], act="relu")
W0, b0 = net.W[0], net.b[0]
std = lambda c: lib.spec["features"][lib.feat(c)]["std"]

# u0: hours of rain today, ramp from 0 (unit value = hours / std)
lib.hinge(net, 0, 0, "precip_hours_today", 0.0, scale=1.0)
net.describe(0, 0, "hours of rain today (ramp from 0)")
# u1: hours above 12 -> subtracted to cap the persistence effect
lib.hinge(net, 0, 1, "precip_hours_today", 12.0, scale=1.0)
net.describe(0, 1, "hours of rain above 12 (cap on persistence)")
# u2/u3: cloud cover pass-through (relu pair)
j = lib.feat("cloud_cover_pct"); W0[2, j] = 1.0; W0[3, j] = -1.0
net.describe(0, 2, "cloud cover above mean (pass-through +)")
net.describe(0, 3, "cloud cover below mean (pass-through -)")
# u4/u5: humidity pass-through (relu pair)
j = lib.feat("humidity_mean_pct"); W0[4, j] = 1.0; W0[5, j] = -1.0
net.describe(0, 4, "humidity above mean (pass-through +)")
net.describe(0, 5, "humidity below mean (pass-through -)")
# u6: pressure above 1015 hPa (high pressure / anticyclone)
lib.hinge(net, 0, 6, "pressure_msl_hpa", 1015.0, scale=1.0)
net.describe(0, 6, "sea-level pressure above 1015 hPa (anticyclone)")

# read-out of D in raw-unit slopes
w = np.zeros(7)
w[0] = 0.25 * std("precip_hours_today")
w[1] = -0.25 * std("precip_hours_today")
# below-mean (dry side) slopes are halved: very dry/clear air is no more than mildly reassuring
w[2] = 0.03 * std("cloud_cover_pct"); w[3] = -0.5 * w[2]
w[4] = 0.04 * std("humidity_mean_pct"); w[5] = -0.5 * w[4]
w[6] = -0.15 * std("pressure_msl_hpa")
cm = lib.spec["features"][lib.feat("cloud_cover_pct")]["mean"]
hm = lib.spec["features"][lib.feat("humidity_mean_pct")]["mean"]
bD = -1.5 + 0.03 * (cm - 35) + 0.04 * (hm - 65)

net.W[1][0] = -w / 2; net.b[1][0] = -bD / 2
net.W[1][1] = w / 2;  net.b[1][1] = bD / 2
net.save()
