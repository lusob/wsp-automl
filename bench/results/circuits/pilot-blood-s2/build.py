"""build.py — hand-written donor circuit.

Domain idea: people who donated recently AND have been donating at a brisk pace
(more donations than ~0.22 per month of donor history) come back; everyone else
(lapsed donors, slow/one-off donors) mostly doesn't.
"""
import numpy as np
import lib

S = {f["name"]: f for f in lib.spec["features"]}
net = lib.Net([6], act="relu")

# ---- pace score P = frequency - 0.22 * months_since_first (raw units) ----
PACE = 0.22  # donations per month of donor history regarded as "regular donor"
wF = lib.per_raw("frequency_donations", 1.0)
wT = lib.per_raw("time_months_since_first", -PACE)
P0 = S["frequency_donations"]["mean"] - PACE * S["time_months_since_first"]["mean"]  # P at z=0


def pace_unit(u, thr, above):
    """relu(P - thr) if above else relu(thr - P)."""
    s = 1.0 if above else -1.0
    net.W[0][u, lib.feat("frequency_donations")] = s * wF
    net.W[0][u, lib.feat("time_months_since_first")] = s * wT
    net.b[0][u] = s * (P0 - thr)


T = 0.7  # pace margin above which a recent donor is predicted to donate
# Units 0/1: pace bonus gated by recency (AND): relu(3*(P - thr) - 3*(recency - 2)).
# At recency 2 this is 3*(P - thr); each extra month since last donation removes 3,
# so lapsed donors (recency >= 4) only fire if P > thr + 2 (never in practice).
R_SL = 3.0
for u, thr in ((0, T), (1, T + 0.6)):
    pace_unit(u, thr, True)
    net.W[0][u] *= 3.0
    net.b[0][u] *= 3.0
    net.W[0][u, lib.feat("recency_months")] = lib.per_raw("recency_months", -R_SL)
    net.b[0][u] += -R_SL * (S["recency_months"]["mean"] - 2.0)
net.describe(0, 0, "recent AND brisk: relu(3*(F - 0.22*T - 0.7) - 3*(recency - 2))")
net.describe(0, 1, "saturation of unit 0: same with margin 1.3 (unit0 - unit1 capped at 1.8)")
pace_unit(2, T, False);       net.describe(0, 2, "pace below margin: relu(0.7 - (F - 0.22*T))")
pace_unit(3, T - 1, False);   net.describe(0, 3, "pace deficit saturation: relu(-0.3 - (F - 0.22*T)) (caps unit 2 at 1)")
lib.hinge(net, 0, 4, "recency_months", 2.5, scale=1.0)
net.describe(0, 4, "lapsed: months since last donation above 2.5 (ramp, raw months)")
lib.hinge(net, 0, 5, "recency_months", 3.5, scale=1.0)
net.describe(0, 5, "lapsed saturation: recency above 3.5 (caps unit 4 at 1 -> step 'recency >= 4')")
# hinge uses z-scale; convert to raw-month slope (1 per month)
for u in (4, 5):
    net.W[0][u] *= S["recency_months"]["std"]
    net.b[0][u] *= S["recency_months"]["std"]

# ---- read-out: d = logit(donated) - logit(no_donation) ----
d = np.zeros(6)
d[0], d[1] = 1.0, -1.0      # + recent-and-brisk bonus (max +1.8)
d[2], d[3] = -1.0, 1.0      # - 1 * clip(0.7 - P, 0, 1)     (max -1: slow donors)
d[4], d[5] = -0.8, 0.8      # - 0.8 * [recency >= 4]        (lapsed donors; ~16% come back)
net.W[1][0] = d / 2
net.W[1][1] = -d / 2
net.b[1][:] = 0.0

net.save()
