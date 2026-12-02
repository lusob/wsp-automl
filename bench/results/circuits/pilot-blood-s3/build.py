"""build.py — hand-written RFM rule network for blood-donation return prediction.

Domain rule: a donor comes back (class 0 = donated) when they are
  RECENT   (last donation <= 4 months ago)       AND
  FREQUENT (>= 4 donations in total)             AND
  REGULAR  (about one donation per 6 months or better: freq >= time_since_first / 6).
Everyone else is predicted no_donation (the 75% prior).
"""
import numpy as np
import lib

net = lib.Net([3, 1], act="sigmoid")
R, F, T = lib.feat("recency_months"), lib.feat("frequency_donations"), lib.feat("time_months_since_first")

# ---- layer 1: near-step detectors (slope ~3 logits per raw unit) ----
lib.hinge(net, 0, 0, "recency_months", 4.5, scale=lib.per_raw("recency_months", 3.0), above=False)
net.describe(0, 0, "RECENT: last donation <= 4 months ago (step at 4.5)")

lib.hinge(net, 0, 1, "frequency_donations", 3.5, scale=lib.per_raw("frequency_donations", 3.0), above=True)
net.describe(0, 1, "FREQUENT: >= 4 donations in total (step at 3.5)")

# REGULAR: sigmoid(k * (freq - time/6 - 0)) written on z inputs
k = 1.5
net.W[0][2, F] = lib.per_raw("frequency_donations", k)
net.W[0][2, T] = lib.per_raw("time_months_since_first", -k / 6)
fmean = lib.raw("frequency_donations", 0.0)
tmean = lib.raw("time_months_since_first", 0.0)
net.b[0][2] = k * (fmean - tmean / 6)
net.describe(0, 2, "REGULAR: donations >= months_since_first / 6 (one per half-year or better)")

# ---- layer 2: AND of the three detectors ----
net.W[1][0, :] = [8.0, 8.0, 8.0]
net.b[1][0] = -8.0 * 2.5
net.describe(1, 0, "ACTIVE DONOR = RECENT AND FREQUENT AND REGULAR")

# ---- read-out: donated logit vs no_donation logit ----
# active -> P(donated) ~0.83 (diff +1.6); otherwise P(donated) ~0.12 (diff -2.0)
net.W[2][0, 0] = 3.6
net.b[2][0] = -2.0
net.b[2][1] = 0.0

net.save()
