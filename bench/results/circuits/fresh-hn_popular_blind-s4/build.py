"""build.py — hand-written 'typical profile' circuit: c1 unless something departs from the profile."""
import lib

net = lib.Net([10], act="sigmoid")

# (column, raw threshold, above?, steepness per std, penalty on the c1-vs-c0 margin)
# Thresholds sit midway between adjacent observed values; penalties are round, hand-chosen numbers.
RULES = [
    ("f6", -33.04, True, 5, 2.0),    # 0 of 5 rows are c1
    ("f9", 16.5, True, 5, 2.0),      # 0 of 4
    ("f2", 49.0, True, 3, 1.0),      # 0 of 1: weak evidence
    ("f8", -44.0, False, 3, 1.0),    # 0 of 1: weak evidence
    ("f4", 4.4, False, 12, 2.0),     # low f4
    ("f4", 12.4, True, 12, 1.5),     # very high f4
    ("f3", -14.6, False, 12, 1.5),   # low f3
    ("f5", -32.4, False, 10, 1.5),   # low f5
    ("f5", -29.4, True, 10, 1.8),    # high f5
]

BASE = 0.8  # margin for a fully typical row (about 69% c1)

for u, (col, thr, above, scale, pen) in enumerate(RULES):
    lib.hinge(net, 0, u, col, thr, scale=scale, above=above)
    net.W[1][0, u] = pen / 2
    net.W[1][1, u] = -pen / 2
    net.describe(0, u, f"soft step: {col} {'>' if above else '<'} {thr} (evidence for c0, {pen})")

# f7 is anything other than L3 (also covers levels never seen in training)
u = len(RULES)
net.W[0][u, lib.feat("f7=L3")] = -8.0
net.b[0][u] = 4.0
net.W[1][0, u] = 1.25
net.W[1][1, u] = -1.25
net.describe(0, u, "soft step: f7 is not L3 (evidence for c0, 2.5)")

net.b[1][0] = -BASE / 2
net.b[1][1] = BASE / 2
net.save()
