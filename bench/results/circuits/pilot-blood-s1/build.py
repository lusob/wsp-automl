"""build.py — hand-written circuit: "recent, new-ish, regular donor" => donated in March 2007."""
import numpy as np
import lib

net = lib.Net([3, 1], act="sigmoid")
R, F, T = lib.feat("recency_months"), lib.feat("frequency_donations"), lib.feat("time_months_since_first")
spec = {f["name"]: f for f in lib.spec["features"]}
mf, mt = spec["frequency_donations"]["mean"], spec["time_months_since_first"]["mean"]

# Layer 1: three soft step detectors (sigmoid), raw-unit slopes converted with per_raw.
# u0: recent donor — last donation <= ~6 months ago (slope 2 per month)
lib.hinge(net, 0, 0, "recency_months", 6, scale=-lib.per_raw("recency_months", -2), above=False)
net.describe(0, 0, "recent: months since last donation < 6 (step)")
# u1: regular donor — at least ~1 donation per 5 months since first: 5*freq - time + 1 > 0
net.W[0][1, F] = lib.per_raw("frequency_donations", 1.0)
net.W[0][1, T] = lib.per_raw("time_months_since_first", -0.2)
net.b[0][1] = 1.0 * mf - 0.2 * mt + 0.2
net.W[0][1] *= 5; net.b[0][1] *= 5
net.describe(0, 1, "regular: donations >= (months since first)/5 - 0.2 (step)")
# u2: relatively new donor — first donation < ~32 months ago (slope 1 per month)
lib.hinge(net, 0, 2, "time_months_since_first", 32, scale=lib.per_raw("time_months_since_first", 1), above=False)
net.describe(0, 2, "new-ish: months since first donation < 32 (step)")

# Layer 2: AND of the three detectors
net.W[1][0] = [10, 10, 10]
net.b[1][0] = -25
net.describe(1, 0, "AND(recent, regular, new-ish)")

# Read-out: outside the profile ~2/24 donate (logit -2.4); inside ~6/8 donate (logit +1.1)
net.W[2][0, 0] = 3.5
net.b[2][0] = -2.4
net.b[2][1] = 0.0
net.save()
