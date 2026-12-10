"""build.py — hand-set evidence score for c1, read out with capped confidence."""
import numpy as np
import lib

net = lib.Net([4], act="relu")

# Evidence for c1, per std of each feature. Signs follow the class means; f9 separates best,
# the others are correlated or weaker, so they get small weights. f3, f6, f8 carry ~no signal.
EVIDENCE = {
    "f9": 1.6,
    "f4": 0.5,
    "f5": 0.5,
    "f7": 0.5,
    "f1": 0.3,
    "f10": 0.2,
    "f2": -0.4,
    "f11": -0.4,
}
BIAS = 1.6  # c1 is the majority class: the boundary sits below the average row
CAP = 4.0   # beyond this margin, extra evidence counts only 20%

w = np.zeros(lib.N_IN)
for name, value in EVIDENCE.items():
    w[lib.feat(name)] = value

# score s = w.z + BIAS
net.W[0][0], net.b[0][0] = w, BIAS
net.W[0][1], net.b[0][1] = -w, -BIAS
net.W[0][2], net.b[0][2] = w, BIAS - CAP
net.W[0][3], net.b[0][3] = -w, -BIAS - CAP
net.describe(0, 0, "evidence for c1: high f9 (main), f4, f5, f7, f1, f10; low f2, f11")
net.describe(0, 1, "evidence for c0: the same score, negative side")
net.describe(0, 2, "c1 evidence beyond the cap (flattens confidence)")
net.describe(0, 3, "c0 evidence beyond the cap (flattens confidence)")

# logit(c1) - logit(c0) = s, with slope 0.2 beyond +-CAP
half = 0.5 * np.array([1.0, -1.0, -0.8, 0.8])
net.W[1][1] = half
net.W[1][0] = -half
net.save()
