"""build.py — hand-written credit-risk network (see BRIEF.md and lib.py).

Layer 1: a single hand-set "bad-risk score" (points like a bank scorecard), passed through a
relu pair (positive part / negative part) plus a couple of near-step detectors.
Read-out: logit_bad - logit_good = score (scaled) + prior.
"""
import numpy as np
import lib

net = lib.Net([2], act="relu")
f = lib.feat

# ---- bad-risk scorecard: positive points = riskier ----
points = {
    # checking account: the strongest signal in German credit
    "checking_status=no checking": -1.6,
    "checking_status=<0": 0.9,
    "checking_status=0<=X<200": 0.8,
    "checking_status=>=200": 0.0,
    # other instalment plans at another bank = already stretched
    "other_payment_plans=bank": 1.2,
    # credit history (in this dataset 'critical' accounts behave well; 'all paid' is risky)
    "credit_history=all paid": 1.0,
    "credit_history=no credits/all paid": -0.3,
    "credit_history=critical/other existing credit": -0.2,
    # purpose
    "purpose=education": 1.0,
    "purpose=new car": 0.3,
    "purpose=used car": -0.2,
    "purpose=radio/tv": -0.1,
    # savings
    "savings_status=<100": 0.3,
    "savings_status=100<=X<500": -0.5,
    "savings_status=no known savings": -0.2,
    # employment: unstable/none is risky; 1-4y stable here
    "employment=unemployed": 0.6,
    "employment=<1": 0.4,
    "employment=1<=X<4": -0.5,
    "employment=>=7": 0.3,
    # collateral
    "property_magnitude=no known property": 0.5,
    "property_magnitude=car": -0.2,
    # third parties (a guarantor is needed when the applicant alone is weak)
    "other_parties=guarantor": 0.7,
    "other_parties=co applicant": 0.2,
    # married/widowed men are a classic low-risk group
    "personal_status=male mar/wid": -0.4,
}
u = 0
for name, p in points.items():
    net.W[0][u, f(name)] = p
# longer loans are riskier: +0.3 per std of duration (~15 months)
net.W[0][u, f("duration")] = 0.3
net.W[0][u + 1] = -net.W[0][u]
net.describe(0, 0, "bad-risk scorecard, positive part (checking, bank plans, history, purpose, savings, employment, property, duration)")
net.describe(0, 1, "bad-risk scorecard, negative part (how clearly safe the applicant is)")

# ---- readout: logit_bad - logit_good = 1.5*score + bias ----
k = 1.5
net.W[1][0, 0], net.W[1][0, 1] = k / 2, -k / 2
net.W[1][1, 0], net.W[1][1, 1] = -k / 2, k / 2
prior = -0.8  # log(10/22): good is the majority class
net.b[1][0], net.b[1][1] = prior / 2, -prior / 2

net.save()
