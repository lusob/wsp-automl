"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([6], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]

# --- main signal: f10, clipped to [6.5, 9.0] (all train rows below 6.5 are c0, above 9.0 are c1) ---
lib.hinge(net, 0, 0, "f10", 6.5, scale=lib.per_raw("f10", 1.0))   # relu(f10 - 6.5), raw units
lib.hinge(net, 0, 1, "f10", 9.0, scale=lib.per_raw("f10", 1.0))   # relu(f10 - 9.0), raw units
net.describe(0, 0, "f10 above 6.5 (1 per raw unit)")
net.describe(0, 1, "f10 above 9.0 (subtracted -> caps the f10 ramp)")

# --- secondary signals, linear pass-through via relu pairs (z units) ---
j2, j4 = lib.feat("f2"), lib.feat("f4")
W0[2, j2], W0[3, j2] = 1.0, -1.0
W0[4, j4], W0[5, j4] = 1.0, -1.0
net.describe(0, 2, "f2 above mean (z)  -> evidence for c0")
net.describe(0, 3, "f2 below mean (z)  -> evidence for c1")
net.describe(0, 4, "f4 above mean (z)  -> evidence for c1")
net.describe(0, 5, "f4 below mean (z)  -> evidence for c0")

# --- read-out: d = logit1 - logit0, split symmetrically ---
SLOPE10, CENTER10 = 2.5, 7.95     # f10 decision point ~7.95 raw
W2, W4 = 0.4, 0.3
d_w = np.zeros(6)
d_w[0], d_w[1] = SLOPE10, -SLOPE10
d_w[2], d_w[3] = -W2, +W2         # -W2 * z_f2
d_w[4], d_w[5] = +W4, -W4         # +W4 * z_f4
d_b = -SLOPE10 * (CENTER10 - 6.5)
W1[1, :], W1[0, :] = d_w / 2, -d_w / 2
b1[1], b1[0] = d_b / 2, -d_b / 2

net.save()
