"""build.py — hand-written diabetes risk circuit (see BRIEF.md and lib.py)."""
import numpy as np
import lib

# Hand-set clinical risk score, in log-odds per RAW unit (domain prior, not fitted):
#   glucose dominates (~+0.035 / mg/dL), BMI (~+0.09 / unit), pedigree (~+0.9 / unit),
#   pregnancies (~+0.12 each), age (~+0.015 / yr), diastolic BP slightly protective.
COEF = {"preg": 0.12, "plas": 0.035, "pres": -0.012, "mass": 0.09, "pedi": 0.9, "age": 0.015}
INTERCEPT = -8.2

net = lib.Net([4], act="relu")

w = np.zeros(lib.N_IN)
b = INTERCEPT
for name, c in COEF.items():
    j = lib.feat(name)
    w[j] = lib.per_raw(name, c)          # weight on z input
    b += c * lib.raw(name, 0.0)          # raw mean contribution
# unit 0 = relu(score), unit 1 = relu(-score): exact pass-through of the linear score
net.W[0][0], net.b[0][0] = w, b
net.W[0][1], net.b[0][1] = -w, -b
net.describe(0, 0, "risk score (log-odds) when positive: glucose, BMI, pedigree, pregnancies, age, -BP")
net.describe(0, 1, "same risk score when negative (relu pair mirror)")

# Age ramp: risk climbs ~0.04 log-odds/yr between 30 and 50, then plateaus (clamped ramp)
lib.hinge(net, 0, 2, "age", 30, scale=1.0)
lib.hinge(net, 0, 3, "age", 50, scale=1.0)
net.describe(0, 2, "age above 30 (1 per std of age)")
net.describe(0, 3, "age above 50 (subtracted -> ramp plateaus at 50)")
AGE_SLOPE = lib.per_raw("age", 0.04)   # log-odds per std of age inside the 30-50 band

# Read-out: logit_pos - logit_neg = score + age ramp
d = np.array([1.0, -1.0, AGE_SLOPE, -AGE_SLOPE])
net.W[1][1] = 0.5 * d
net.W[1][0] = -0.5 * d
net.save()
