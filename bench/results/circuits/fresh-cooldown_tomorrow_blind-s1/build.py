"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Idea: class c0 is a narrow profile — ALL of these hold at once:
  low f2, high f3, high f6, low f9, high f11.
Each is a soft step (sigmoid) in layer 1; the read-out counts them and calls c0
only when (nearly) all five fire: a soft 5-way AND.
"""
import numpy as np
import lib

net = lib.Net([5], act="sigmoid")

# (feature, raw threshold, direction above?, slope per std)
rules = [
    ("f2", 36.90, False, 6.0, "f2 below 36.9 (low f2)"),
    ("f3", -497.9, True, 6.0, "f3 above -497.9 (high f3)"),
    ("f6", 15.0, True, 6.0, "f6 above 15 (f6 level >= 16)"),
    ("f9", 42.3, False, 6.0, "f9 below 42.3 (low f9)"),
    ("f11", 52.5, True, 6.0, "f11 above 52.5 (high f11)"),
]
for u, (name, thr, above, s, txt) in enumerate(rules):
    lib.hinge(net, 0, u, name, thr, scale=s, above=above)
    net.describe(0, u, "soft step: " + txt)

# read-out: c0 logit = 6 * (soft count - 4.3): c0 only when essentially all five fire; c1 logit = 0
net.W[1][0, :] = 6.0
net.b[1][0] = -6.0 * 4.3
net.W[1][1, :] = 0.0
net.b[1][1] = 0.0
net.save()
