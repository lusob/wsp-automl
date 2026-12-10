"""build.py - one hand-set additive score, read out with a saturating piecewise-linear curve."""
import numpy as np
import lib

net = lib.Net([4], act="relu")

# Score s in z units: high = c1. Weight is shared across correlated columns so that
# no single noisy column decides.
SCORE = {
    "f9": 0.80, "f4": 0.25,                 # level block: low -> c0
    "f2": -0.40, "f10": 0.25,               # second block: high f2 / low f10 -> c0
    "f1": 0.10, "f5": 0.10,                 # weak support, same direction as f10
}
THR = -0.36      # boundary: below the mean, because c1 is the majority class
KNEE = 1.0       # distance from the boundary after which evidence grows slowly

w = np.zeros(lib.N_IN)
for name, v in SCORE.items():
    w[lib.feat(name)] = v

# (direction, offset from the boundary, description)
units = [
    (+1, 0.0, "score above boundary: evidence for c1"),
    (-1, 0.0, "score below boundary: evidence for c0"),
    (+1, KNEE, "score far above boundary: damps c1 evidence"),
    (-1, KNEE, "score far below boundary: damps c0 evidence"),
]
for u, (d, off, text) in enumerate(units):
    net.W[0][u] = d * w
    net.b[0][u] = -d * THR - off
    net.describe(0, u, text)

# logit(c1) - logit(c0): slope 4 near the boundary, slope 1 beyond the knee
half = np.array([2.0, -2.0, -1.5, 1.5])
net.W[1][1] = half
net.W[1][0] = -half

net.save()
