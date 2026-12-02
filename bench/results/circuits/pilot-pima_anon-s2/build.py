"""build.py — hand-written risk-score network (see BRIEF.md and lib.py).

Expert prior: glucose (f2) dominates, then BMI (f6), pedigree (f7), pregnancies (f1), age (f8).
f3/f4/f5 use 0 as a "missing" code, so they are left out.
"""
import numpy as np
import lib

# Hand-set risk slopes per raw unit (log-odds of c1), and the centre each is measured from.
SLOPES = {"f2": 0.035, "f6": 0.09, "f7": 0.9, "f1": 0.12, "f8": 0.015}
CENTRE = {"f2": 120.0, "f6": 32.0, "f7": 0.47, "f1": 3.8, "f8": 33.0}
OFFSET = -0.75  # prior: ~35% positives

net = lib.Net([5], act="relu")
W0, b0 = net.W[0], net.b[0]

# Unit 0/1: the linear risk score split into positive and negative parts (relu pair).
bias = OFFSET
for name, s in SLOPES.items():
    j = lib.feat(name)
    W0[0, j] = lib.per_raw(name, s)
    bias += s * (lib.spec["features"][j]["mean"] - CENTRE[name])
b0[0] = bias
W0[1] = -W0[0]
b0[1] = -bias
net.describe(0, 0, "risk score (glucose, BMI, pedigree, pregnancies, age) when positive")
net.describe(0, 1, "risk score when negative")

# Unit 2: very high glucose (> 165) step-ish bonus.
lib.hinge(net, 0, 2, "f2", 165, scale=4)
net.describe(0, 2, "glucose above 165 (near-step)")
# Unit 3: low glucose (< 105) step-ish penalty.
lib.hinge(net, 0, 3, "f2", 105, scale=4, above=False)
net.describe(0, 3, "glucose below 105 (near-step)")

# Unit 4: same ramp shifted by one unit, so u2 - u4 is a step in [0,1] (glucose > ~165-172).
lib.hinge(net, 0, 4, "f2", 165, scale=4)
b0[4] -= 1.0
net.describe(0, 4, "cap for the glucose>165 step (u2 - u4 saturates at 1)")

# Read-out: logit_c1 - logit_c0 = score + extras; split symmetrically.
r = np.array([1.0, -1.0, 0.5, -0.25, -0.5])
net.W[1][1] = r / 2
net.W[1][0] = -r / 2
net.save()
