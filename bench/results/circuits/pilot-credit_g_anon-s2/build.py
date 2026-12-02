"""build.py — hand-written credit-style scorecard (see BRIEF.md and lib.py).

Logit(c1 = 'good') = prior + sum of four hand-set sub-scores. Each sub-score is a
linear unit in layer 1, passed through a relu pair (pos / neg part) so the read-out
can reconstruct it exactly: s = relu(s) - relu(-s).
"""
import numpy as np
import lib

F = lib.feat

# ---- sub-scores: dict of input -> weight (log-odds for 'good'), plus a raw-unit bias
groups = {}

# 1) account / checking status (f1): L2, L3 good; L0, L1 weaker
groups["account"] = ({F("f1=L0"): -0.5, F("f1=L1"): -0.7, F("f1=L2"): 0.6, F("f1=L3"): 0.8}, 0.0)

# 2) loan burden: longer duration and very large amount are riskier
#    duration: -0.035 log-odds per month (centered at mean); amount: per-1000 slope on z
g = {F("f2"): lib.per_raw("f2", -0.035), F("f5"): lib.per_raw("f5", -0.00006)}
groups["burden"] = (g, 0.0)

# 3) history / savings / collateral
groups["history"] = ({
    F("f3=L1"): 0.6, F("f3=L3"): -0.2,            # credit history
    F("f6=L0"): -0.6, F("f6=L1"): 0.3, F("f6=L4"): 0.3, F("f6=L2"): -0.1,  # savings
    F("f12=L2"): -0.8,                             # property: none/unknown
    F("f14=L2"): -0.6, F("f14=L0"): 0.3,           # other installment plans
    F("f15=L1"): 0.3, F("f15=L2"): -0.5, F("f15=L0"): -0.5,  # housing
}, 0.0)

# 4) applicant profile: age, personal status, job, purpose, foreign worker, employment
groups["profile"] = ({
    F("f13"): lib.per_raw("f13", 0.02),
    F("f9=L0"): -0.5, F("f9=L3"): 0.3, F("f9=L2"): 0.3,
    F("f17=L3"): -0.4,
    F("f4=L3"): -0.5, F("f4=L9"): -0.5, F("f4=L0"): 0.4,
    F("f20=L0"): 0.5,
    F("f7=L1"): 0.3,
}, 0.0)

names = list(groups)
net = lib.Net([2 * len(names)], act="relu")
for k, name in enumerate(names):
    w, b = groups[name]
    for j, v in w.items():
        net.W[0][2 * k, j] = v
        net.W[0][2 * k + 1, j] = -v
    net.b[0][2 * k] = b
    net.b[0][2 * k + 1] = -b
    net.describe(0, 2 * k, f"{name} sub-score, positive part (evidence for good)")
    net.describe(0, 2 * k + 1, f"{name} sub-score, negative part (evidence for bad)")
    # read-out: logit diff (c1 - c0) gets +s; split symmetrically over the two logits
    net.W[1][1, 2 * k] = 0.5
    net.W[1][1, 2 * k + 1] = -0.5
    net.W[1][0, 2 * k] = -0.5
    net.W[1][0, 2 * k + 1] = 0.5

prior = 0.85  # log(0.70/0.30): good loans are the majority
net.b[1][1] = prior / 2
net.b[1][0] = -prior / 2
net.save()
