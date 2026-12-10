"""build.py — hand-written rule: c0 = high f1, unless f6 is raised or f5 is low."""
import numpy as np
import lib

net = lib.Net([7], act="relu")


def ramp(unit, name, raw_threshold, above, text):
    """relu unit measured in RAW units of the feature past the threshold."""
    lib.hinge(net, 0, unit, name, raw_threshold, scale=lib.per_raw(name, 1.0), above=above)
    net.describe(0, unit, text)


ramp(0, "f1", 12.0, True, "f1 above 12 (evidence for c0 starts)")
ramp(1, "f1", 13.2, True, "f1 above 13.2 (flattens the f1 ramp)")
ramp(2, "f1", 14.0, True, "f1 above 14 (mild extra evidence for c0)")
ramp(3, "f6", 23.95, True, "f6 above 23.95 (veto on c0 starts)")
ramp(4, "f6", 24.95, True, "f6 above 24.95 (caps the f6 veto)")
ramp(5, "f5", 18.0, False, "f5 below 18 (veto on c0 starts)")
ramp(6, "f5", 16.0, False, "f5 below 16 (caps the f5 veto)")

# Score for c0 minus c1, in logits
F1_GAIN = 4.2 / 1.2   # +4.2 in total between f1 = 12 and 13.2
score = np.array([F1_GAIN, -F1_GAIN, 0.5, -4.5, 4.5, -1.5, 1.5])
PRIOR = -3.0          # low f1: c0 is rare

# Split the score evenly over the two logits
net.W[1][0] = score / 2
net.W[1][1] = -score / 2
net.b[1][:] = [PRIOR / 2, -PRIOR / 2]
net.save()
