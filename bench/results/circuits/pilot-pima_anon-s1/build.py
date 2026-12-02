"""build.py — hand-written diabetes risk circuit (Pima-like data: f1 pregnancies, f2 glucose,
f3 blood pressure, f6 BMI, f7 pedigree, f8 age)."""
import numpy as np
import lib

# Clinical risk score (per raw unit), a textbook-style logistic risk for type-2 diabetes:
# logit(diabetes) = -8.4 + 0.035*glucose + 0.09*BMI + 0.12*pregnancies + 0.9*pedigree
#                   + 0.015*age - 0.013*bloodpressure
SLOPES = {"f2": 0.035, "f6": 0.09, "f1": 0.12, "f7": 0.9, "f8": 0.015, "f3": -0.013}
INTERCEPT = -8.4
NAMES = {"f2": "glucose", "f6": "BMI", "f1": "pregnancies", "f7": "pedigree", "f8": "age", "f3": "blood pressure"}

net = lib.Net([2 * len(SLOPES) + 3], act="relu")
c1 = 1
b_out = INTERCEPT
for k, (f, s) in enumerate(SLOPES.items()):
    j = lib.feat(f)
    w = lib.per_raw(f, s)          # logit change per z unit
    up, dn = 2 * k, 2 * k + 1
    net.W[0][up, j] = 1.0          # relu(z)
    net.W[0][dn, j] = -1.0         # relu(-z)
    net.W[1][c1, up] = w
    net.W[1][c1, dn] = -w
    b_out += s * lib.spec["features"][j]["mean"]   # score at z=0 (the mean row)
    net.describe(0, up, f"{NAMES[f]} above its mean (z, pass-through +)")
    net.describe(0, dn, f"{NAMES[f]} below its mean (z, pass-through -)")

# Nonlinear extras (units 12..14)
u = 2 * len(SLOPES)
# Elevated-glucose step: risk accelerates through 120 -> 135 mg/dL; clip(ramp, 0, 1) via two hinges.
STEP = 0.9
lib.hinge(net, 0, u, "f2", 120, scale=lib.per_raw("f2", 1 / 15))
lib.hinge(net, 0, u + 1, "f2", 135, scale=lib.per_raw("f2", 1 / 15))
net.W[1][c1, u] = STEP
net.W[1][c1, u + 1] = -STEP
net.describe(0, u, "glucose ramp starting at 120 (reaches 1 at 135)")
net.describe(0, u + 1, "glucose ramp starting at 135 (subtracted -> step saturates)")
# Pedigree cap: remove the linear pedigree effect beyond 1.2 (outlier robustness).
lib.hinge(net, 0, u + 2, "f7", 1.2, scale=1.0)
net.W[1][c1, u + 2] = -lib.per_raw("f7", SLOPES["f7"])
net.describe(0, u + 2, "pedigree above 1.2 (cancels further pedigree risk)")

net.b[1][c1] = b_out
net.save()
