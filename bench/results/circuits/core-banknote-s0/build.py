"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Circuit:
 1. A hand-set linear "genuineness" score S (raw units):
        S = 7.9*variance + 4.2*skewness + 5.3*curtosis + 0.6*entropy - 7.3
    Genuine notes have higher wavelet variance; at equal variance, genuine notes
    have higher skewness AND curtosis.
 2. A "flat arm" detector: forged notes form an arm with curtosis < -3 and
    skewness 2..6 that reaches variance ~2.4, past where S alone flips. In train, every
    note with curtosis < -3 is forged if skewness <= 6, genuine if skewness >= 7.
        arm = relu( (-3 - curt) - 3*relu(skew - 6) )      -> adds forged evidence
"""
import numpy as np
import lib

COEF = {"variance": 7.9, "skewness": 4.2, "curtosis": 5.3, "entropy": 0.6}
BIAS = -7.3
SCALE = 0.5  # S is ~±3 at the border, ~±20 typical; shrink to sensible logits
ARM_W = 2.0  # forged logit per raw curtosis unit below -3 inside the arm

net = lib.Net([4, 3], act="relu")
w = np.zeros(lib.N_IN)
b = BIAS
for name, c in COEF.items():
    f = lib.spec["features"][lib.feat(name)]
    w[lib.feat(name)] = lib.per_raw(name, c)   # weight on z input
    b += c * f["mean"]                           # x = z*std + mean
w *= SCALE
b *= SCALE

# ---- layer 1
net.W[0][0], net.b[0][0] = w, b
net.W[0][1], net.b[0][1] = -w, -b
net.describe(0, 0, "genuine evidence: relu(S), S = 0.5*(7.9var+4.2skew+5.3curt+0.6ent-7.3)")
net.describe(0, 1, "forged evidence: relu(-S)")
lib.hinge(net, 0, 2, "curtosis", -3.0, scale=lib.per_raw("curtosis", 1.0), above=False)
net.describe(0, 2, "curtosis below -3 (1 per raw unit)")
lib.hinge(net, 0, 3, "skewness", 6.0, scale=lib.per_raw("skewness", 1.0), above=True)
net.describe(0, 3, "skewness above 6 (1 per raw unit)")

# ---- layer 2
net.W[1][0, 0] = 1.0
net.describe(1, 0, "pass-through relu(S): genuine evidence")
net.W[1][1, 1] = 1.0
net.describe(1, 1, "pass-through relu(-S): forged evidence")
net.W[1][2, 2] = 1.0
net.W[1][2, 3] = -3.0
net.describe(1, 2, "flat-arm forgery: curtosis < -3 AND skewness not > 6 (veto by high skew)")

# ---- read-out: logits [forged, genuine]
net.W[2][1, 0] = 1.0
net.W[2][0, 1] = 1.0
net.W[2][0, 2] = ARM_W
net.save()
