"""build.py — hand-written credit-style scorecard as a 1-hidden-layer relu MLP."""
import numpy as np
import lib

F = lib.feat
net = lib.Net([9], act="relu")
W0, b0 = net.W[0], net.b[0]

# Layer 1: one-hot detectors (relu of a 0/1 indicator is the indicator itself).
# (unit, inputs, description, score weight toward c1)
units = [
    (0, ["f1=L3"],          "f1=L3: account level with the best repayment share (88% c1)",   +1.5),
    (1, ["f1=L1"],          "f1=L1: account level with the worst repayment share (80% c0)",  -1.5),
    (2, ["f6=L4", "f6=L1"], "f6 in {L4,L1}: favourable savings level (all c1)",              +1.5),
    (3, ["f12=L3"],         "f12=L3: favourable property level (all c1)",                     +1.5),
    (4, ["f15=L2", "f15=L0"], "f15 not L1: minority housing level (riskier)",                 -1.0),
    (5, ["f7=L3"],          "f7=L3: favourable employment level (88% c1)",                    +0.7),
    (6, ["f17=L3", "f17=L2"], "f17 in {L3,L2}: favourable job level (all c1)",                +1.0),
    (7, ["f7=L4"],          "f7=L4: unfavourable employment level",                           -1.0),
    (8, ["f14=L0"],         "f14=L0: other payment plan level (riskier, 43% c0)",              -1.5),
]
score_w = np.zeros(9)
for u, names, text, w in units:
    for n in names:
        W0[u, F(n)] = 1.0
    net.describe(0, u, text)
    score_w[u] = w

# Read-out: score = sum(w * unit) - 0.25 ; split symmetrically into the two logits,
# scaled by 0.8 so typical margins are ~1-4 logits.
k = 0.8
bias = -0.25
net.W[1][1, :] = +k / 2 * score_w
net.W[1][0, :] = -k / 2 * score_w
net.b[1][1] = +k / 2 * bias
net.b[1][0] = -k / 2 * bias
net.save()
