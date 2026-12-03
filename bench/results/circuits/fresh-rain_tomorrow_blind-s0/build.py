"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Hand-set "c1 evidence" score in z units: every feature with a clear class-mean
# shift gets weight 0.5 with the sign of that shift (naive-Bayes-like, equal weights).
#   low f13, low f5, low f2, low f3  -> c1 ;  high f4 -> c1
SCORE = {"f13": -0.5, "f5": -0.5, "f2": -0.5, "f3": -0.5, "f4": +0.5}

net = lib.Net([4], act="relu")
for f, w in SCORE.items():
    net.W[0][0, lib.feat(f)] = w
    net.W[0][1, lib.feat(f)] = -w
net.describe(0, 0, "relu(+score): c1 evidence (low f13/f5/f2/f3, high f4)")
net.describe(0, 1, "relu(-score): c0 evidence (mirror of unit 0)")

# f5 sits at a hard ceiling (-15.99) for ~half the rows, mostly c0. Being clearly below
# it (< -16.12) is the single best c1 sign. Near-step built from a clamped steep ramp:
# step = relu(S*(t - z5)) - relu(S*(t - z5) - 1)  in [0, 1].
S, j5, t5 = 30.0, lib.feat("f5"), lib.z("f5", -16.12)
net.W[0][2, j5], net.b[0][2] = -S, S * t5
net.W[0][3, j5], net.b[0][3] = -S, S * t5 - 1.0
net.describe(0, 2, "f5 below -16.12 (steep ramp, saturates via unit 3)")
net.describe(0, 3, "clamp for unit 2: (unit2 - unit3) is a 0/1 step 'f5 < -16.12'")

# logit(c1) - logit(c0) = 0.7*score + 1.6*step - 0.85
net.W[1][1] = [0.35, -0.35, 0.8, -0.8]   # c1 logit
net.W[1][0] = [-0.35, 0.35, -0.8, 0.8]   # c0 logit
net.b[1][:] = [0.425, -0.425]
net.save()
