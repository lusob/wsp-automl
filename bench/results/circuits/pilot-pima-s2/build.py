"""build.py — hand-written diabetes risk circuit (see BRIEF.md and lib.py).

Idea: a clinician's logistic risk score plus one interaction.
  Linear part: glucose dominates, BMI second, then pregnancies, pedigree, age,
  all pushing towards "positive" (each passed through as a relu pair).
  Interaction: high glucose matters most when the woman is also obese
  (the classic Pima split: plas > ~127-140, then BMI > ~30).
Layer 1: relu pairs (linear pass-through) + ramp pairs for two thresholds.
Layer 2: copies the linear units, turns ramp pairs into clipped steps
  G = [plas >= 140], O = [BMI >= 30], and AND = relu(G + O - 1).
Read-out: risk score s; logits are (-s/2, +s/2).
"""
import numpy as np
import lib

# risk weight per z-unit (domain priors, roughly the classic Pima logistic model)
LIN = {"plas": 0.8, "mass": 0.6, "preg": 0.35, "pedi": 0.3, "age": 0.15}
STEPS = [("plas", 127, "glucose >= 127"), ("mass", 30, "BMI >= 30 (obese)")]
W_G, W_O, W_AND = 0.0, 0.3, 1.2  # step weights in the risk score
BIAS = -1.0           # prior (~34% positive), shifted for the added step mass
GAIN = 1.4            # overall confidence scale of the score
SC = 8                # steepness of the steps (full step within 1/8 std)

n1 = 2 * len(LIN) + 2 * len(STEPS)
nlin = 2 * len(LIN)
n2 = nlin + len(STEPS) + 1
net = lib.Net([n1, n2], act="relu")
W1, b1, W2, b2 = net.W[0], net.b[0], net.W[1], net.b[1]
risk = np.zeros(n2)

# ---- layer 1 -----------------------------------------------------------
u = 0
for name, w in LIN.items():
    j = lib.feat(name)
    W1[u, j] = 1.0
    net.describe(0, u, f"{name} above train mean (z, positive part)")
    W1[u + 1, j] = -1.0
    net.describe(0, u + 1, f"{name} below train mean (z, negative part)")
    u += 2
for name, thr, text in STEPS:
    lib.hinge(net, 0, u, name, thr, scale=SC)
    net.describe(0, u, f"{text}: steep ramp starting at threshold")
    lib.hinge(net, 0, u + 1, name, thr, scale=SC)
    b1[u + 1] -= 1.0
    net.describe(0, u + 1, f"{text}: same ramp delayed by 1 (difference = clipped step)")
    u += 2

# ---- layer 2 -----------------------------------------------------------
for k, (name, w) in enumerate(LIN.items()):
    W2[2 * k, 2 * k] = 1.0
    net.describe(1, 2 * k, f"{name} above mean (copy)")
    risk[2 * k] = w
    W2[2 * k + 1, 2 * k + 1] = 1.0
    net.describe(1, 2 * k + 1, f"{name} below mean (copy)")
    risk[2 * k + 1] = -w
G, O, AND = nlin, nlin + 1, nlin + 2
W2[G, nlin + 0], W2[G, nlin + 1] = 1.0, -1.0
net.describe(1, G, "G: step glucose >= 140 (0/1)")
W2[O, nlin + 2], W2[O, nlin + 3] = 1.0, -1.0
net.describe(1, O, "O: step BMI >= 30 (0/1)")
W2[AND, [nlin, nlin + 2]] = 1.0
W2[AND, [nlin + 1, nlin + 3]] = -1.0
b2[AND] = -1.0
net.describe(1, AND, "G AND O: high glucose in an obese woman")
risk[G], risk[O], risk[AND] = W_G, W_O, W_AND

# ---- read-out ----------------------------------------------------------
s = GAIN * risk
net.W[2][1, :] = s / 2
net.W[2][0, :] = -s / 2
net.b[2][1] = GAIN * BIAS / 2
net.b[2][0] = -GAIN * BIAS / 2
net.save()
