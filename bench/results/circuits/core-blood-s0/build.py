"""build.py — write the network by hand here (see BRIEF.md and lib.py).

Idea (domain): a donor returns in March 2007 if they gave recently AND are a dense regular giver
(>= 5 donations and on average at least one donation per 5 months of their donor career).
Everyone else is a low-probability returner, the more so the longer since their last visit.
"""
import numpy as np
import lib

net = lib.Net([5, 3], act="sigmoid")
W0, b0, W1, b1, W2, b2 = net.W[0], net.b[0], net.W[1], net.b[1], net.W[2], net.b[2]
REC, FRQ, TIM = "recency_months", "frequency_donations", "time_months_since_first"
mean = {c: lib.raw(c, 0.0) for c in (REC, FRQ, TIM)}


def linear_step(u, coefs, thr, k, text):
    """sigmoid(k * (sum_c coef_c * raw_c - thr)): near-step detector on a raw-unit linear score."""
    pre_b = -thr
    for c, a in coefs.items():
        W0[u, lib.feat(c)] = lib.per_raw(c, k * a)
        pre_b += a * mean[c]
    b0[u] = k * pre_b
    net.describe(0, u, text)


# layer 1: detectors (features are integers, so thresholds sit on half-steps; slope 3 per raw unit)
linear_step(0, {REC: -1}, -6.5, 3.0, "recent: last donation <= 6 months ago")
linear_step(1, {FRQ: 1}, 4.5, 3.0, "regular: >= 5 donations")
linear_step(2, {FRQ: 1, TIM: -0.2}, -0.1, 3.0,
            "dense: donations >= career_months / 5 (at least one donation per 5 months)")
linear_step(3, {REC: -1}, -9.5, 3.0, "fairly recent: last donation <= 9 months ago")
linear_step(4, {REC: 1}, 21.5, 3.0, "lapsed: last donation > 21 months ago")

# layer 2: AND gate + pass-throughs (sigmoid(6*(sum - (n-0.5))))
K = 6.0
W1[0, [0, 1, 2]] = K; b1[0] = -K * 2.5
net.describe(1, 0, "AND: recent & >=5 donations & dense giver  -> likely returner")
W1[1, 3] = K; b1[1] = -K * 0.5
net.describe(1, 1, "pass-through of 'last donation <= 9 months'")
W1[2, 4] = K; b1[2] = -K * 0.5
net.describe(1, 2, "pass-through of 'lapsed > 21 months'")

# read-out: logit[donated] - logit[no_donation]; no_donation logit fixed at 0.
# Shrunk train log-odds per cell: last donation 10-21 mo 12% -> -1.95; <= 9 mo but not a dense
# regular ~21% -> -1.35; > 21 mo 4% -> -2.9; recent dense regular 64.5% (n=62) -> +0.5
W2[0, :] = [1.85, 0.6, -0.95]
b2[0] = -1.95
net.save()
