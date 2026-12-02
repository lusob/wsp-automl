"""build.py — hand-written circuit: donor returns if RECENT and REPEAT and STEADY."""
import numpy as np
import lib

net = lib.Net([3, 1], act="sigmoid")
M = {f["name"]: f["mean"] for f in lib.spec["features"]}
S = {f["name"]: f["std"] for f in lib.spec["features"]}
REC, FRQ, TIM = lib.feat("recency_months"), lib.feat("frequency_donations"), lib.feat("time_months_since_first")

# unit 0: recent donor, recency <= ~5 months (3 logits per month)
lib.hinge(net, 0, 0, "recency_months", 5.0, scale=lib.per_raw("recency_months", 3.0), above=False)
net.describe(0, 0, "RECENT: last donation within ~5 months (sigmoid step)")

# unit 1: repeat donor, frequency >= 6 (3 logits per donation)
lib.hinge(net, 0, 1, "frequency_donations", 5.5, scale=lib.per_raw("frequency_donations", 3.0))
net.describe(0, 1, "REPEAT: at least 6 donations (sigmoid step)")

# unit 2: steady donor, donations keep pace with tenure: freq - 0.14*months_since_first > 0.15
c, rate, theta = 3.0, 0.14, 0.15
net.W[0][2, FRQ] = c * S["frequency_donations"]
net.W[0][2, TIM] = -c * rate * S["time_months_since_first"]
net.b[0][2] = c * (M["frequency_donations"] - rate * M["time_months_since_first"] - theta)
net.describe(0, 2, "STEADY: >= ~1 donation per 7 months of tenure (freq - 0.14*months_since_first)")

# layer 2: AND of the three detectors
net.W[1][0, :] = 6.0
net.b[1][0] = -6.0 * 2.5
net.describe(1, 0, "ACTIVE REGULAR = RECENT AND REPEAT AND STEADY")

# read-out: logit(donated) = 4.5*AND - 2.2 ; logit(no_donation) = 0
net.W[2][0, 0] = 4.5
net.b[2][0] = -2.2
net.W[2][1, 0] = 0.0
net.b[2][1] = 0.0
net.save()
