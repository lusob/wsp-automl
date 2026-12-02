"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Design: one tanh layer of soft "feature above threshold" detectors (+1 above, -1 below),
read out as signed votes per cultivar.
"""
import numpy as np
import lib

net = lib.Net([10], act="tanh")

# (unit, feature, raw threshold, scale per std, description)
detectors = [
    (0, "flavanoids", 1.45, 3.0, "flavanoids > 1.45 (cultivar 2 lies below: max 1.39)"),
    (1, "flavanoids", 2.40, 3.0, "flavanoids > 2.4 (cultivar 0 lies above, cultivar 1 median 2.1)"),
    (2, "color_intensity", 3.80, 3.0, "color intensity > 3.8 (cultivar 1 lies below)"),
    (3, "proline", 750.0, 3.0, "proline > 750 (cultivar 0 lies above)"),
    (4, "alcohol", 12.90, 3.0, "alcohol > 12.9 (cultivar 1 mostly below)"),
    (5, "hue", 0.80, 3.0, "hue > 0.80 (cultivar 2 mostly below)"),
    (6, "od280/od315_of_diluted_wines", 2.20, 3.0, "OD280/315 > 2.2 (cultivar 2 lies below)"),
    (7, "color_intensity", 7.50, 2.0, "color intensity > 7.5 (only cultivar 2 goes very dark)"),
    (8, "ash", 2.08, 4.0, "ash > 2.08 (below it: only cultivar 1 in train)"),
    (9, "alcalinity_of_ash", 17.5, 4.0, "alcalinity of ash > 17.5 (cultivar 2 never below 18)"),
]
for u, f, t, s, d in detectors:
    lib.hinge(net, 0, u, f, t, scale=s)
    net.describe(0, u, d)

# Read-out: W[c, u] = w means "detector above" adds w to class c, "below" subtracts w.
W = net.W[1]
# cultivar 0: high proline, high flavanoids, high alcohol
W[0, 3] = 2.2   # proline is the key cultivar-0 marker (its min is 780)
W[0, 1] = 0.8
W[0, 7] = -0.3
# cultivar 1: pale colour, lower alcohol, low proline
W[1, 2] = -1.5
W[1, 4] = -0.8
W[1, 3] = -0.8
# cultivar 2: very low flavanoids, low hue, low OD ratio, dark colour
W[2, 0] = -1.5
W[2, 1] = -0.3
W[2, 5] = -0.8
W[2, 6] = -0.8
W[2, 7] = 0.4
W[2, 2] = 1.0   # pale colour vetoes cultivar 2 (its min colour is 3.85)

# One-sided cues: weight w plus bias -w (or +w) so the cue is ~0 for typical wines and only
# acts (by 2w) when the wine falls below the threshold.
W[1, 8] = -1.0   # low ash -> +2 for cultivar 1
W[2, 9] = 0.8    # low alcalinity -> -1.6 for cultivar 2
net.b[1][:] = [0.0, 1.0, -0.8]
net.save()
