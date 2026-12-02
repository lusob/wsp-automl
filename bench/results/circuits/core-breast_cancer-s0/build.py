"""build.py — hand-written additive malignancy score made of clipped ramps."""
import numpy as np
import lib

# (feature, ramp start, ramp end, points when fully on)
RAMPS = [
    ("worst concave points", 0.11, 0.16, 3.0),
    ("worst area",           700., 1000., 3.0),
    ("worst texture",        20.,  30.,  1.5),
    ("worst smoothness",     0.12, 0.16, 1.0),
    ("area error",           20.,  45.,  1.0),
    ("worst concavity",      0.20, 0.40, 1.0),
    ("mean concave points",  0.04, 0.07, 1.5),
]
THRESH = 5.2   # points needed to call malignant
GAIN = 0.8     # logit scale per point

net = lib.Net([2 * len(RAMPS) + 2], act="relu")
W1 = np.zeros(2 * len(RAMPS))
for i, (name, a, b, pts) in enumerate(RAMPS):
    ua, ub = 2 * i, 2 * i + 1
    width_z = lib.z(name, b) - lib.z(name, a)
    s = 1.0 / width_z                      # so relu rises 1 over the ramp
    lib.hinge(net, 0, ua, name, a, scale=s)
    lib.hinge(net, 0, ub, name, b, scale=s)
    net.describe(0, ua, f"{name} above {a} (reaches 1 at {b})")
    net.describe(0, ub, f"{name} above {b} (subtracted to clip the ramp at 1)")
    W1[ua], W1[ub] = pts, -pts

# small-tumour discount: clipped ramp of worst area falling from 600 to 500, worth -2 points
us, ut = 2 * len(RAMPS), 2 * len(RAMPS) + 1
sw = 1.0 / (lib.z("worst area", 600.) - lib.z("worst area", 500.))
lib.hinge(net, 0, us, "worst area", 600., scale=sw, above=False)
lib.hinge(net, 0, ut, "worst area", 500., scale=sw, above=False)
net.describe(0, us, "worst area below 600 (reaches 1 at 500): small tumour")
net.describe(0, ut, "worst area below 500 (subtracted to clip the small-tumour ramp at 1)")
W1 = np.concatenate([W1, [-2.0, 2.0]])

# score S = sum of clipped ramps * points; logit diff = GAIN*(S - THRESH)
net.W[1][1, :] = GAIN / 2 * W1
net.W[1][0, :] = -GAIN / 2 * W1
net.b[1][1] = -GAIN / 2 * THRESH
net.b[1][0] = GAIN / 2 * THRESH
net.save()
