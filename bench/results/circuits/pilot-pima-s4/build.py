"""build.py — hand-written diabetes risk circuit (see CIRCUIT.md)."""
import numpy as np
import lib

net = lib.Net([4], act="relu")
f = lib.feat

# Domain risk score, per raw unit (typical clinical magnitudes for Pima):
#   glucose +0.035/mg/dL, BMI +0.09/kg/m2, pregnancies +0.12, pedigree +0.95,
#   age +0.015/yr, diastolic BP -0.013/mmHg.  Converted to z-units via per_raw.
w = np.zeros(lib.N_IN)
w[f("plas")] = lib.per_raw("plas", 0.035)
w[f("mass")] = lib.per_raw("mass", 0.09)
w[f("preg")] = lib.per_raw("preg", 0.12)
w[f("pedi")] = lib.per_raw("pedi", 0.95)
w[f("age")] = lib.per_raw("age", 0.015)
w[f("pres")] = lib.per_raw("pres", -0.013)
b_score = -0.6  # roughly the log-odds at the average patient (prior ~1/3 positive)

# unit 0/1: relu pair passing the score through (positive / negative part)
net.W[0][0], net.b[0][0] = w, b_score
net.W[0][1], net.b[0][1] = -w, -b_score
net.describe(0, 0, "risk score positive part: glucose, BMI, pregnancies, pedigree, age up; BP down")
net.describe(0, 1, "risk score negative part (low-risk evidence)")

# unit 2: very high glucose (>155) step-ish bonus — frank hyperglycaemia
lib.hinge(net, 0, 2, "plas", 155, scale=2)
net.describe(0, 2, "glucose above 155 (ramp, 2 per std)")
# unit 3: low glucose (<95) extra protection
lib.hinge(net, 0, 3, "plas", 95, scale=2, above=False)
net.describe(0, 3, "glucose below 95 (ramp, 2 per std)")

# read-out: logit1 - logit0 = score + extras, split symmetrically
d = np.array([1.0, -1.0, 1.0, -1.0])
net.W[1][1] = 0.5 * d
net.W[1][0] = -0.5 * d
net.save()
