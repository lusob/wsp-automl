"""build.py — hand-written diabetes risk circuit (see CIRCUIT.md)."""
import numpy as np
import lib

# Clinical risk score, log-odds per RAW unit (domain-expert style, not fitted here).
COEF = {
    "preg": 0.12,    # each pregnancy adds risk
    "plas": 0.035,   # glucose is the dominant signal
    "pres": -0.013,  # mild negative once others accounted for
    "mass": 0.09,    # obesity
    "pedi": 0.9,     # family history
    "age": 0.015,    # older -> more risk
}
INTERCEPT = -8.4   # puts the 50% point near glucose ~140 for an average woman

net = lib.Net([3], act="relu")

w = np.zeros(lib.N_IN)
bias = INTERCEPT
for name, c in COEF.items():
    j = lib.feat(name)
    f = lib.spec["features"][j]
    w[j] = c * f["std"]          # z-input weight giving slope c per raw unit
    bias += c * f["mean"]        # raw = z*std + mean

# unit 0 = relu(score), unit 1 = relu(-score): exact pass-through of the linear score
net.W[0][0], net.b[0][0] = w, bias
net.W[0][1], net.b[0][1] = -w, -bias
net.describe(0, 0, "risk score (log-odds) when positive: glucose, BMI, pregnancies, pedigree, age, -BP")
net.describe(0, 1, "negated risk score when negative (protective side)")

# unit 2: measured 2h insulin above 80 (insu=0 means missing -> contributes nothing).
# High insulin at a given glucose = pancreas still compensating -> lowers risk 0.0025/unit.
lib.hinge(net, 0, 2, "insu", 80, scale=1)
net.describe(0, 2, "2h insulin above 80 (z units); missing/low insulin = 0")
ins = -0.0025 * lib.spec["features"][lib.feat("insu")]["std"]   # log-odds per z unit

# read-out: logit_pos - logit_neg = score + insulin correction
net.W[1][1] = [0.5, -0.5, ins / 2]
net.W[1][0] = [-0.5, 0.5, -ins / 2]
net.b[1][:] = 0.0
net.save()
