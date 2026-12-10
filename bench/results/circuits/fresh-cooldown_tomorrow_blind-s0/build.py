"""build.py — hand-written network: c0 = (low f1) AND (low f2) AND (low f12) AND (low f13)."""
import numpy as np
import lib

net = lib.Net([4, 1], act="sigmoid")

# Layer 1: soft "below threshold" detectors (sigmoid steps). (feature, raw threshold, slope per raw unit)
steps = [
    ("f1", 9.0, 4.0),       # c0 max 8.53; c1 above it at 9.32, 9.73
    ("f2", 37.095, 60.0),   # c0 max 37.06; c1 just above at 37.13, 37.18
    ("f12", -7.5, 2.0),     # c0 max -8.40; c0-lookalike c1 rows sit near -5
    ("f13", -31.5, 4.0),    # c0 max -31.85; c1 near at -31.19
]
for u, (name, thr, slope) in enumerate(steps):
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, slope), above=False)
    net.describe(0, u, f"{name} below {thr} (soft step, ~1 when clearly below)")

# Layer 2: AND of the four detectors: sigmoid(8 * (sum - 3.35)) -> ~1 only if all four fire.
net.W[1][0, :] = 8.0
net.b[1][0] = -8.0 * 3.35
net.describe(1, 0, "AND: low f1 & low f2 & low f12 & low f13 (c0 profile)")

# Read-out: logit_c0 - logit_c1 = 5.1*h - 3.5  (≈ +1.6 when profile matches, ≈ -3.5 otherwise)
net.W[2][0, 0] = 5.1
net.b[2][0] = -3.5
net.W[2][1, 0] = 0.0
net.b[2][1] = 0.0

net.save()
