"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Points-based rule model: every detector adds/subtracts evidence for c1 (logit difference c1 - c0).
Steps are clamped ramps built from two relu units: relu(r + .5) - relu(r - .5), r = (x - thr)/width.
"""
import numpy as np
import lib

STEPS = [
    # (feature, raw threshold, ramp width (raw), above?, points for c1, description)
    ("f13", -17.2, 0.2, True, -1.2, "f13 at its cap (> -17.2): strong c0 sign"),
    ("f7", -40.3, 0.3, False, +1.2, "f7 very low (< -40.3): c1"),
    ("f7", -38.9, 0.2, True, +1.2, "f7 high (> -38.9): c1 (middle band of f7 is c0)"),
    ("f12", -5.32, 0.1, True, +1.0, "f12 above -5.3: c1"),
    ("f12", -3.7, 0.1, True, +0.7, "f12 above -3.7: more c1"),
    ("f2", 36.8, 0.05, False, +1.0, "f2 low (< 36.8): c1"),
    ("f10", 52.5, 0.5, True, +0.7, "f10 high (> 52.5): c1"),
    ("f10", 49.8, 0.5, False, -0.7, "f10 low (< 49.8): c0"),
    ("f4", -21.6, 0.4, True, +0.6, "f4 high (> -21.6): c1"),
    ("f4", -26.4, 0.5, False, -0.8, "f4 low (< -26.4): c0"),
]
F1_SLOPE = -0.7   # logit points per std of f1 (low f1 -> c1)
BIAS = -1.35      # centres the expected points total near the class prior
SCALE = 1.0       # global confidence

n_units = 2 + 2 * len(STEPS)
net = lib.Net([n_units], act="relu")
W0, b0, W1, b1 = net.W[0], net.b[0], net.W[1], net.b[1]
read = np.zeros(n_units)  # contribution of each unit to (logit c1 - logit c0)

# f1 linear pass-through via relu pair
j = lib.feat("f1")
W0[0, j], W0[1, j] = 1.0, -1.0
read[0], read[1] = F1_SLOPE, -F1_SLOPE
net.describe(0, 0, "relu(+z f1): f1 above average -> c0")
net.describe(0, 1, "relu(-z f1): f1 below average -> c1")

for k, (name, thr, width, above, pts, text) in enumerate(STEPS):
    j = lib.feat(name)
    f = lib.spec["features"][j]
    sgn = 1.0 if above else -1.0
    # r = sgn * (x - thr) / width, x = z*std + mean
    w = sgn * f["std"] / width
    c = sgn * (f["mean"] - thr) / width
    ua, ub = 2 + 2 * k, 3 + 2 * k
    W0[ua, j], b0[ua] = w, c + 0.5
    W0[ub, j], b0[ub] = w, c - 0.5
    read[ua], read[ub] = pts, -pts
    net.describe(0, ua, text + " [ramp start]")
    net.describe(0, ub, text + " [ramp cap; subtract]")

W1[1] = 0.5 * SCALE * read
W1[0] = -0.5 * SCALE * read
b1[1], b1[0] = 0.5 * SCALE * BIAS, -0.5 * SCALE * BIAS
net.save()
