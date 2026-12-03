"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Idea: f5 is the dominant signal (c1 rows sit at f5 >= -28.85, c0 rows at f5 <= -28.87).
# Build a clipped ramp in raw f5 units from -29.6 to -28.1 (two relu hinges), and read it out
# so the logit difference crosses zero at the midpoint -28.862 and saturates at about +-3.
net = lib.Net([2], act="relu")
k = lib.per_raw("f5", 1.0)            # slope 1 per raw unit of f5
LO, HI, MID = -29.6, -28.1, -28.862
lib.hinge(net, 0, 0, "f5", LO, scale=k)
lib.hinge(net, 0, 1, "f5", HI, scale=k)
net.describe(0, 0, "f5 above -29.6 (rises 1 per raw unit)")
net.describe(0, 1, "f5 above -28.1 (subtracted to cap the ramp)")

A = 2.0                               # half of the logit-difference slope (4 per raw unit)
ramp = np.array([1.0, -1.0])          # u0 - u1 = clip(f5 + 29.6, 0, 1.5)
net.W[1][1] = A * ramp
net.W[1][0] = -A * ramp
off = A * (MID - LO)                  # centre the decision at MID
net.b[1][1] = -off
net.b[1][0] = off
net.save()
