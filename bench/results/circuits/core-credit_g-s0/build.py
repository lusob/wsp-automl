"""build.py — hand-written credit-scoring network.

Idea: a classic scorecard. One linear "goodness" score (log-odds of good, hand-set per level from
domain knowledge + the class shares in the brief, shrunk toward 0 for small levels) is passed through
a relu pair; a few nonlinear detectors (big loan, young applicant) add penalties. Output: good logit =
score, bad logit = 0.
"""
import numpy as np
import lib

net = lib.Net([8], act="relu")
F = lib.feat

# ---- linear scorecard: log-odds of "good" -------------------------------------------------
w = {
    # checking account: the strongest signal
    "checking_status=no checking": +0.9,
    "checking_status=<0": -0.6,
    "checking_status=0<=X<200": -0.35,
    "checking_status=>=200": +0.4,
    # credit history (counter-intuitive but well known: 'critical' = has other credits, repays)
    "credit_history=critical/other existing credit": +0.5,
    "credit_history=no credits/all paid": -1.0,
    "credit_history=all paid": -0.9,
    # purpose
    "purpose=radio/tv": +0.2,
    "purpose=used car": +0.6,
    "purpose=new car": -0.25,
    "purpose=furniture/equipment": -0.25,
    "purpose=business": -0.25,
    "purpose=education": -0.25,
    "purpose=retraining": +0.3,
    "purpose=other": +0.3,
    # savings
    "savings_status=<100": -0.25,
    "savings_status=100<=X<500": -0.25,
    "savings_status=no known savings": +0.5,
    "savings_status=500<=X<1000": +0.6,
    "savings_status=>=1000": +0.7,
    # employment stability
    "employment=<1": -0.25,
    "employment=unemployed": -0.25,
    "employment=4<=X<7": +0.2,
    "employment=>=7": +0.15,
    # personal status
    "personal_status=male single": +0.1,
    "personal_status=male mar/wid": +0.1,
    "personal_status=female div/dep/mar": -0.15,
    "personal_status=male div/sep": -0.3,
    # other parties
    "other_parties=guarantor": +0.4,
    "other_parties=co applicant": -0.2,
    # property
    "property_magnitude=real estate": +0.3,
    "property_magnitude=no known property": -0.5,
    # other instalment plans
    "other_payment_plans=none": +0.1,
    "other_payment_plans=bank": -0.4,
    "other_payment_plans=stores": -0.6,
    # housing
    "housing=own": +0.2,
    "housing=rent": -0.3,
    "housing=for free": -0.3,
    # foreign worker 'no' is almost always good
    "foreign_worker=no": +0.8,
    # numeric (per std)
    "duration": -0.40,
    "installment_commitment": -0.12,
}
score = np.zeros(lib.N_IN)
for k, v in w.items():
    score[F(k)] = v
prior = 0.85  # log(368/157)

# unit 0/1: relu pair passing the linear score through
net.W[0][0] = score;  net.b[0][0] = prior
net.W[0][1] = -score; net.b[0][1] = -prior
net.describe(0, 0, "scorecard log-odds of good (positive part)")
net.describe(0, 1, "scorecard log-odds of good (negative part)")

# unit 2: troubled checking AND large loan, ramp above 4000 DM (1 per std = 2658 DM)
lib.hinge(net, 0, 2, "credit_amount", 4000, scale=1.0)
net.W[0][2, F("checking_status=no checking")] = -10.0
net.W[0][2, F("checking_status=>=200")] = -10.0
net.describe(0, 2, "checking <200 AND credit amount above 4000 (ramp, 1 per 2658 DM)")

# units 3/4: clipped step 'age < 26', gated to applicants with a troubled checking account
# (<0 or 0..200). For 'no checking' / '>=200' a -10 offset keeps both parts at 0.
k = 8.0
t = lib.z("age", 26.0)
for u, off in [(3, +0.5), (4, -0.5)]:
    net.W[0][u, F("age")] = -k
    net.W[0][u, F("checking_status=no checking")] = -10.0
    net.W[0][u, F("checking_status=>=200")] = -10.0
    net.b[0][u] = k * t + off
net.describe(0, 3, "young (age < ~26) AND checking <200, step part A")
net.describe(0, 4, "young AND checking <200, step part B (clip at 1)")

# unit 5: troubled checking AND duration beyond 24 months (ramp, 1 per 11.6 months)
lib.hinge(net, 0, 5, "duration", 24, scale=1.0)
net.W[0][5, F("checking_status=no checking")] = -10.0
net.W[0][5, F("checking_status=>=200")] = -10.0
net.describe(0, 5, "checking <200 AND duration above 24 months (ramp)")

# units 6/7: same gated ramps starting later; subtracted at read-out so units 2 and 5 saturate
lib.hinge(net, 0, 6, "credit_amount", 8000, scale=1.0)
lib.hinge(net, 0, 7, "duration", 42, scale=1.0)
for u in (6, 7):
    net.W[0][u, F("checking_status=no checking")] = -10.0
    net.W[0][u, F("checking_status=>=200")] = -10.0
net.describe(0, 6, "checking <200 AND amount above 8000 (cancels unit 2 beyond 8000)")
net.describe(0, 7, "checking <200 AND duration above 42 months (cancels unit 5 beyond 42)")

# ---- read-out ------------------------------------------------------------------------------
G = 1  # good logit row
net.W[1][G, 0] = 1.0
net.W[1][G, 1] = -1.0
net.W[1][G, 2] = -0.4
net.W[1][G, 3] = -0.6
net.W[1][G, 4] = +0.6
net.W[1][G, 5] = -0.5
net.W[1][G, 6] = +0.4
net.W[1][G, 7] = +0.5
net.W[1][G] *= 0.85  # temperature: soften over-confident logits (argmax unchanged)
net.save()
