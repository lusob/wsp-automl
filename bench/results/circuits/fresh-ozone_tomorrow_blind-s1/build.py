"""build.py — hand-written network: two linear evidence scores passed through relu pairs."""
import lib

net = lib.Net([4], act="relu")

# Positive = evidence for c0. Weights are round numbers in z units, chosen from
# class-conditional means / overlap of each feature.
MAIN = {"f9": 1.2, "f1": 1.0, "f10": 0.8}
SUPPORT = {"f2": 0.4, "f8": -0.4, "f7": 0.3, "f3": -0.2}

for unit, (weights, sign) in enumerate([(MAIN, 1), (MAIN, -1), (SUPPORT, 1), (SUPPORT, -1)]):
    for name, w in weights.items():
        net.W[0][unit, lib.feat(name)] = sign * w

net.describe(0, 0, "main evidence for c0: f9, f1, f10 above average")
net.describe(0, 1, "main evidence for c1: f9, f1, f10 below average")
net.describe(0, 2, "supporting evidence for c0: high f2, f7; low f8, f3")
net.describe(0, 3, "supporting evidence for c1: low f2, f7; high f8, f3")

# Read-out: margin (c0 - c1) = 1.8 * (main + support + 0.3); split evenly over both logits.
GAIN = 1.8
BIAS = 0.3  # c0 is the more common class
for unit, sign in enumerate([1, -1, 1, -1]):
    net.W[1][0, unit] = sign * GAIN / 2
    net.W[1][1, unit] = -sign * GAIN / 2
net.b[1][0] = GAIN * BIAS / 2
net.b[1][1] = -GAIN * BIAS / 2

net.save()
