"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Rule (RFM-style data: f1 = months since last event, f2 = count, f3 = 250*f2 redundant, f4 = tenure):
    c0  if (f1 <= 3 and f2 >= 6) or (f1 <= 4 and f2 >= 8)      -- recent AND frequent
    c1  otherwise (prior 75%)
"""
import numpy as np
import lib

net = lib.Net([8, 2], act="relu")
W0, b0 = net.W[0], net.b[0]


def step_pair(u, name, thr, above):
    """Units u, u+1: relu(s+0.5) - relu(s-0.5) with s = (x-thr) (or thr-x) in raw units.
    Integer-valued features with half-integer thr -> exact 0/1 step."""
    j = lib.feat(name)
    sign = 1.0 if above else -1.0
    w = sign * lib.per_raw(name, 1.0)          # 1 per raw unit
    base = -w * lib.z(name, thr)               # s = sign*(x - thr)
    W0[u, j], b0[u] = w, base + 0.5
    W0[u + 1, j], b0[u + 1] = w, base - 0.5


step_pair(0, "f1", 3.5, above=False)   # A: f1 <= 3
step_pair(2, "f1", 4.5, above=False)   # B: f1 <= 4
step_pair(4, "f2", 5.5, above=True)    # C: f2 >= 6
step_pair(6, "f2", 7.5, above=True)    # D: f2 >= 8
for u, txt in [(0, "f1<=3 ramp (upper)"), (1, "f1<=3 ramp (lower, subtract)"),
               (2, "f1<=4 ramp (upper)"), (3, "f1<=4 ramp (lower, subtract)"),
               (4, "f2>=6 ramp (upper)"), (5, "f2>=6 ramp (lower, subtract)"),
               (6, "f2>=8 ramp (upper)"), (7, "f2>=8 ramp (lower, subtract)")]:
    net.describe(0, u, txt)

# Layer 2: AND gates on the 0/1 steps (step = unit_upper - unit_lower)
W1, b1 = net.W[1], net.b[1]
W1[0, [0, 1, 4, 5]] = [1, -1, 1, -1]; b1[0] = -1   # v0 = A AND C : recent(<=3) & frequent(>=6)
W1[1, [2, 3, 6, 7]] = [1, -1, 1, -1]; b1[1] = -1   # v1 = B AND D : recent(<=4) & very frequent(>=8)
net.describe(1, 0, "AND: f1<=3 and f2>=6 (recent & frequent)")
net.describe(1, 1, "AND: f1<=4 and f2>=8 (recent & very frequent)")

# Read-out: logit(c0) - logit(c1); outside region ~2/23 c0 -> -2.4, inside ~6/7 c0 -> ~+2
net.W[2][0] = [4.2, 4.4]
net.b[2][0] = -2.4
net.b[2][1] = 0.0
net.save()
