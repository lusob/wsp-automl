"""build.py — two-factor linear score plus small votes, carried through relu pairs."""
import numpy as np
import lib

net = lib.Net([10], act="relu")

# Each factor is an average of z-scored, correlated columns (averaging cancels noise).
FACTORS = [
    ("A = (f10 - f2)/2", {"f10": 0.5, "f2": -0.5}, 2.4),   # strongest: gap 1.4, within-class var ~0.55
    ("B = (f4 + f9)/2", {"f4": 0.5, "f9": 0.5}, 1.5),      # gap 1.2, within-class var ~0.85
    ("C = f5", {"f5": 1.0}, 0.3),                          # mostly redundant with A, small vote
    ("D = -f11", {"f11": -1.0}, 0.4),                      # weak alone (gap 0.5), but f11 rises with A within class
    ("E = f7", {"f7": 1.0}, 0.2),                          # weakest signal (gap 0.35), so the smallest vote
]
# Bias: sum of slope * -(midpoint of the class means) plus log prior odds log(22/10) ~ 0.75
BIAS = 2.4 * 0.27 + 1.5 * 0.22 + 0.3 * 0.25 + 0.4 * 0.10 + 0.2 * 0.07 + 0.75

for k, (name, weights, slope) in enumerate(FACTORS):
    pos, neg = 2 * k, 2 * k + 1
    for col, w in weights.items():
        net.W[0][pos, lib.feat(col)] = w
        net.W[0][neg, lib.feat(col)] = -w
    net.describe(0, pos, f"{name}, amount above average: evidence for c1")
    net.describe(0, neg, f"{name}, amount below average: evidence for c0")
    # logit difference (c1 - c0) gets slope * factor, split evenly over the two logits
    net.W[1][1, pos], net.W[1][0, pos] = slope / 2, -slope / 2
    net.W[1][1, neg], net.W[1][0, neg] = -slope / 2, slope / 2

net.b[1][:] = [-BIAS / 2, BIAS / 2]
net.save()
