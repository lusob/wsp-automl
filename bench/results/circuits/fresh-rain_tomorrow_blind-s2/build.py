"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([8], act="relu")
F = lib.feat

# Hand-set "c1 evidence" score in z units: signs follow class-conditional means,
# weights roughly proportional to how separated the classes are.
score = {
    "f13": -0.9,  # low f13 -> c1 (strongest)
    "f6": -0.5,   # low f6 -> c1
    "f9": -0.5,   # low f9 -> c1
    "f4": +0.5,   # high f4 -> c1
    "f3": -0.4,   # low f3 -> c1
    "f10": -0.4,  # low f10 -> c1
    "f5": -0.3,   # low f5 -> c1 (overlaps with f13)
    "f2": -0.3,   # low f2 -> c1
}
CLIP = 2.0
for name, w in score.items():
    net.W[0][0, F(name)] = w    # relu(s)
    net.W[0][1, F(name)] = -w   # relu(-s)
    net.W[0][4, F(name)] = w    # relu(s - CLIP)
    net.W[0][5, F(name)] = -w   # relu(-s - CLIP)
net.b[0][4] = -CLIP
net.b[0][5] = -CLIP
net.describe(0, 0, "positive part of the c1-evidence score (low f13/f6/f9/f3/f10/f5/f2, high f4)")
net.describe(0, 1, "negative part of the same score (evidence for c0)")
net.describe(0, 4, "score excess above +2 (subtracted: clips the score)")
net.describe(0, 5, "score excess below -2 (subtracted: clips the score)")

# f13 below -20 as a 0..1 step = ramp(u2) - ramp(u3)
# threshold in the gap between f13 levels -20.11 and -19.58
lib.hinge(net, 0, 2, "f13", -19.85, scale=4, above=False)
lib.hinge(net, 0, 3, "f13", -19.85 - 2.905 / 4, scale=4, above=False)
net.describe(0, 2, "f13 below -19.85 (steep ramp)")
net.describe(0, 3, "f13 below ~-20.7 (saturates unit 2 into a 0..1 step)")

# f6 at its lowest level (12.53; next level is 14.26) as a 0..1 step
d6 = 14.26 - 12.53
lib.hinge(net, 0, 6, "f6", 12.53 + d6 / 2, scale=1, above=False)
lib.hinge(net, 0, 7, "f6", 12.53 + d6 / 2 - 0.1 * 2.239, scale=1, above=False)
net.W[0][6] *= 10; net.b[0][6] *= 10   # step height 1 over 0.1 std
net.W[0][7] *= 10; net.b[0][7] *= 10
net.describe(0, 6, "f6 at its lowest level (~12.5), ramp")
net.describe(0, 7, "f6 lowest level, offset ramp (unit6 - unit7 = 0..1 step)")

k = 1.0   # logits per score unit (score clipped to [-2, 2])
step13 = 1.5
step6 = 2.5
W = net.W[1][1]
W[0], W[1], W[4], W[5] = k, -k, -k, k
W[2], W[3] = step13, -step13
W[6], W[7] = step6, -step6
net.b[1][1] = np.log(14 / 18) - 0.5 * step13
net.save()
