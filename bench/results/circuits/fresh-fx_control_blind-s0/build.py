"""build.py — small hand-set score, one interaction, one f1 band (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([7], act="relu")
f = lib.feat

# Linear score towards c1, weights per std, signs and rough sizes from class-mean gaps.
# f5 gets a positive weight despite its tiny gap: it is anti-correlated with f3,
# and the sum f3+f5 is higher in c1.
SCORE = {"f2": 0.3, "f3": 0.7, "f5": 0.45, "f4": -0.2, "f6": -0.2}
for name, w in SCORE.items():
    net.W[0][0, f(name)] = w
    net.W[0][1, f(name)] = -w
net.describe(0, 0, "positive part of linear c1 score (f2, f3, f5 up; f4, f6 down)")
net.describe(0, 1, "negative part of the same score (evidence for c0)")

# f2 matters mostly when f6 is at its low level: z_f2 if f6 low, switched off if f6 high.
z_low = lib.z("f6", 23.3928)
net.W[0][2, f("f2")] = 1.0
net.W[0][2, f("f6")] = -2.0
net.b[0][2] = 2.0 * z_low
net.describe(0, 2, "f2 above its mean AND f6 at its low level")

# f1 band = u3 - u4 - u5 + u6: 1 at levels 11.30 and 12.78, 0 at 9.83, 14.25 and 15.72.
LEVELS = [9.8309, 11.3032, 12.7755, 14.2478]
for k, level in enumerate(LEVELS):
    step_z = lib.z("f1", 11.3032) - lib.z("f1", 9.8309)
    lib.hinge(net, 0, 3 + k, "f1", level, scale=1.0 / step_z)
    net.describe(0, 3 + k, f"f1 band corner: ramp above {level:.2f}, 1 per level")

# Read-out: antisymmetric logits.
BAND = -0.7  # f1 levels 11.30 / 12.78 lean c0
to_c1 = np.array([1.0, -1.0, 0.6, BAND, -BAND, -BAND, BAND])
bias = 0.3   # offsets the band so the average stays near the prior
net.W[1][1] = 0.5 * to_c1
net.W[1][0] = -0.5 * to_c1
net.b[1][:] = [-0.5 * bias, 0.5 * bias]
net.save()
