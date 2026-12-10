"""build.py — a hand-set soft box around the compact c0 region; everything else is c1."""
import numpy as np
import lib

# (feature, raw threshold, penalise above?, penalty per raw unit beyond the threshold)
PENALTIES = [
    ("f1", 12.2, False, 3.0),
    ("f1", 14.5, True, 1.5),
    ("f2", 17.8, False, 6.0),
    ("f2", 18.3, True, 10.0),
    ("f5", 19.2, False, 3.0),
    ("f6", 23.75, True, 5.0),
    ("f8", -5.3, False, 0.3),   # weak: one of the four c0 rows has a low f8
]
FLOOR = -3.5    # c0-vs-c1 log-odds far from the box (p about 0.03)
INSIDE = 1.2    # c0-vs-c1 log-odds inside the box (p about 0.77)

net = lib.Net([len(PENALTIES), 1], act="relu")

# Layer 0: one hinge per box side, in units of log-odds penalty.
for u, (name, thr, above, slope) in enumerate(PENALTIES):
    lib.hinge(net, 0, u, name, thr, scale=lib.per_raw(name, slope), above=above)
    side = "above" if above else "below"
    net.describe(0, u, f"penalty for {name} {side} {thr} ({slope} per raw unit)")

# Layer 1: soft AND. Starts full and is drained by the penalties, never below 0.
net.W[1][0, :] = -1.0
net.b[1][0] = INSIDE - FLOOR
net.describe(1, 0, "c0 evidence: full inside the box, drained by penalties down to 0")

# Read-out: split the margin symmetrically across the two logits.
net.W[2][0, 0], net.W[2][1, 0] = 0.5, -0.5
net.b[2][0], net.b[2][1] = FLOOR / 2, -FLOOR / 2

net.save()
