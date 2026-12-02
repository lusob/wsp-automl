"""build.py — hand-written credit-risk scorecard as an MLP.

Layer 1: one linear "goodness" score S (domain-expert scorecard, positive = good risk),
passed through a relu pair (S+ and S-), plus a few step detectors for strong risk flags.
Read-out: logit_good - logit_bad = S + flags.
"""
import numpy as np
import lib

net = lib.Net([7], act="relu")
F = lib.feat

# ---- scorecard weights (raw-unit slopes or one-hot points), positive = good ----
w = np.zeros(lib.N_IN)
# checking account: strongest predictor
w[F("checking_status=no checking")] = +1.2
w[F("checking_status=0<=X<200")] = -0.4
w[F("checking_status=<0")] = -1.3
w[F("checking_status=>=200")] = 0.0
# credit history (classic German-credit pattern: 'critical' is actually low risk)
w[F("credit_history=critical/other existing credit")] = +0.5
w[F("credit_history=no credits/all paid")] = -0.6
w[F("credit_history=all paid")] = -0.6
# purpose
w[F("purpose=used car")] = +0.6
w[F("purpose=radio/tv")] = +0.2
w[F("purpose=new car")] = -0.3
w[F("purpose=education")] = -0.5
w[F("purpose=repairs")] = -0.4
w[F("purpose=domestic appliance")] = -0.2
# savings
w[F("savings_status=<100")] = -0.4
w[F("savings_status=no known savings")] = +0.6
w[F("savings_status=>=1000")] = +0.4
w[F("savings_status=500<=X<1000")] = +0.4
# employment
w[F("employment=unemployed")] = -0.5
w[F("employment=<1")] = -0.3
w[F("employment=>=7")] = +0.3
# other plans, housing, property, guarantor
w[F("other_payment_plans=bank")] = -0.6
w[F("other_payment_plans=stores")] = -0.4
w[F("housing=rent")] = -0.4
w[F("housing=for free")] = -0.2
w[F("property_magnitude=real estate")] = +0.4
w[F("property_magnitude=no known property")] = -0.3
w[F("other_parties=guarantor")] = +0.5
w[F("foreign_worker=no")] = +0.4
# numerics (slopes per raw unit, converted to z weights)
w[F("duration")] = lib.per_raw("duration", -0.025)            # -0.25 per 10 months
w[F("credit_amount")] = lib.per_raw("credit_amount", -0.00006)  # -0.3 per 5000 DM
w[F("installment_commitment")] = lib.per_raw("installment_commitment", -0.15)
w[F("age")] = lib.per_raw("age", +0.01)
# bias: prior log-odds of good (~0.8) re-centred for the z-scored numerics
bias = 0.8

net.W[0][0] = w;  net.b[0][0] = bias
net.W[0][1] = -w; net.b[0][1] = -bias
net.describe(0, 0, "scorecard S positive part: relu(S), S = expert goodness score")
net.describe(0, 1, "scorecard S negative part: relu(-S)")
# capped step detectors: step = relu(s*(x-t)) - relu(s*(x-t) - 1), always in [0,1]
def step(u_a, u_b, name, thr, scale, above, text):
    lib.hinge(net, 0, u_a, name, thr, scale=scale, above=above)
    lib.hinge(net, 0, u_b, name, thr, scale=scale, above=above)
    net.b[0][u_b] -= 1.0
    net.describe(0, u_a, text + " (ramp)")
    net.describe(0, u_b, text + " (cap: ramp minus 1)")
step(2, 5, "duration", 30, 1.2, True, "long loan: duration above ~30, saturating at ~41 months")
step(3, 6, "age", 26, 3.0, False, "young applicant: age below ~26, saturating at ~22")
# AND: checking <0 and savings <100 -> both liquidity buffers missing
net.W[0][4, F("checking_status=<0")] = 1.0
net.W[0][4, F("savings_status=<100")] = 1.0
net.b[0][4] = -1.0
net.describe(0, 4, "no buffer: checking <0 AND savings <100")

# ---- read-out: logit_good = S + flags, logit_bad = 0 ----
g = 1  # class 'good'
net.W[1][g, 0] = 1.0
net.W[1][g, 1] = -1.0
net.W[1][g, 2] = -0.4; net.W[1][g, 5] = +0.4   # long-loan step
net.W[1][g, 3] = -0.3; net.W[1][g, 6] = +0.3   # young step
net.W[1][g, 4] = -0.5
net.b[1][g] = 0.0
net.save()
