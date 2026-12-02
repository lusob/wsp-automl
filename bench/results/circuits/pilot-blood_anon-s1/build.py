"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Hypothesis (blood-donation style data: f1 = months since last donation, f2 = number of
donations, f3 = 250*f2, f4 = months since first donation). Minority class c0 = a donor who
is *recent* (last donation <= 4 months ago) AND donates at a *high rate*
(f2 / f4 >= ~0.2 per month, linearised as f2 - 0.2*f4 >= -0.4). Everyone else -> c1.
"""
import numpy as np
import lib

net = lib.Net([4, 1], act="relu")
W0, b0 = net.W[0], net.b[0]


def set_raw_linear(unit, coefs, const):
    """Layer-0 unit pre-activation = sum(coef * raw_feature) + const, expressed on z inputs."""
    bias = const
    for name, c in coefs.items():
        f = lib.spec["features"][lib.feat(name)]
        W0[unit, lib.feat(name)] = c * f["std"]
        bias += c * f["mean"]
    b0[unit] = bias


# Recency step: A = relu(5.5 - f1) - relu(4.5 - f1)  -> 1 if f1 <= 4.5, 0 if f1 >= 5.5
set_raw_linear(0, {"f1": -1.0}, 5.5)
set_raw_linear(1, {"f1": -1.0}, 4.5)
net.describe(0, 0, "recency ramp: relu(5.5 - months since last donation)")
net.describe(0, 1, "recency ramp clip: relu(4.5 - months since last); unit0-unit1 = step 'recent <= 4 months'")

# Rate step: g = (f2 - 0.2*f4 + 0.4)/1.6 + 0.5 ; B = relu(g) - relu(g - 1)
# -> 1 when f2 - 0.2*f4 >= 0.4, 0 when f2 - 0.2*f4 <= -1.2 (about 0.2 donations per month)
set_raw_linear(2, {"f2": 1 / 1.6, "f4": -0.2 / 1.6}, 0.4 / 1.6 + 0.5)
set_raw_linear(3, {"f2": 1 / 1.6, "f4": -0.2 / 1.6}, 0.4 / 1.6 - 0.5)
net.describe(0, 2, "donation-rate ramp: frequency - 0.2*months-since-first (high = donates often)")
net.describe(0, 3, "donation-rate ramp clip; unit2-unit3 = step 'rate >= ~0.2 donations/month'")

# Layer 2: AND = relu(A + B - 1)
net.W[1][0] = [1.0, -1.0, 1.0, -1.0]
net.b[1][0] = -1.0
net.describe(1, 0, "AND: recent donor AND high donation rate")

# Read-out: c0 logit - c1 logit = -2.3 (base rate 2/23 outside the rule) + 3.0 * AND (6/9 inside)
net.W[2][0, 0] = 3.0
net.b[2][0] = -2.3
net.W[2][1, 0] = 0.0
net.b[2][1] = 0.0

net.save()
