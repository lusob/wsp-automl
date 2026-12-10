"""build.py — hand-written circuit: "a warm-up day followed by falling pressure tends to cool off tomorrow".

Domain logic: day-to-day max temperature mean-reverts; a day that warmed sharply (warm advection ahead of a
front) is the classic setup for a drop of >= 2 C the next day, and falling pressure signals an approaching front.
"""
import numpy as np
import lib

DT, DP = "temp_max_change_24h_c", "pressure_change_24h_hpa"
T_DT = 1.7          # warm-up threshold (C) where the two classes are ~even

net = lib.Net([4], act="relu")

# unit 0: how much today warmed beyond +1.7 C
lib.hinge(net, 0, 0, DT, T_DT, scale=1.0, above=True)
net.describe(0, 0, "today's max-temp rise above +1.7 C (warm-up ahead of a front)")
# unit 1: how far below +1.7 C today's change is (no warm-up -> no rebound)
lib.hinge(net, 0, 1, DT, T_DT, scale=1.0, above=False)
net.describe(0, 1, "today's max-temp change below +1.7 C (no warm-up to give back)")
# unit 2: falling pressure (front approaching)
lib.hinge(net, 0, 2, DP, 0.0, scale=1.0, above=False)
net.describe(0, 2, "24h pressure fall (front approaching)")
# unit 3: rising pressure (front already passed / high building)
lib.hinge(net, 0, 3, DP, 0.0, scale=1.0, above=True)
net.describe(0, 3, "24h pressure rise (high building, cooling already happened)")

# read-out: margin m = logit(cooler) - logit(not), in raw units
#   m = +1.5/C above 1.7, -1.0/C below 1.7, +0.1/hPa of fall, -0.1/hPa of rise
w = np.zeros(4)
w[0] = lib.per_raw(DT, 1.5)
w[1] = lib.per_raw(DT, -1.0)
w[2] = lib.per_raw(DP, 0.1)
w[3] = lib.per_raw(DP, -0.1)
net.W[1][0, :] = w          # cooler logit
net.b[1][0] = 0.0
net.W[1][1, :] = 0.0        # 'not' logit is the reference
net.b[1][1] = 0.0

net.save()
