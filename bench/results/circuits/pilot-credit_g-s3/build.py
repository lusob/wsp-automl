"""build.py — hand-written credit-risk scorecard as a 1-hidden-layer relu MLP.

Every hidden unit is a non-negative "evidence" unit (relu of a non-negative sum of one-hots,
or a hinge on a numeric feature). Good-evidence units add to the `good` logit, bad-evidence
units add to the `bad` logit. Weights are log-odds-style points chosen from credit-domain
knowledge (classic German-credit scorecard directions), moderated by the train profile.
"""
import numpy as np
import lib

net = lib.Net([14], act="relu")
W0, b0 = net.W[0], net.b[0]
GOOD, BAD = 1, 0
readout = {}  # unit -> class it supports


def onehots(u, weights, cls, text):
    for name, w in weights.items():
        W0[u, lib.feat(name)] = w
    readout[u] = cls
    net.describe(0, u, text)


# --- checking account (strongest single signal) ---
onehots(0, {"checking_status=no checking": 1.2, "checking_status=>=200": 0.6}, GOOD,
        "checking: no account (+1.2) or >=200 DM (+0.6) -> good")
onehots(1, {"checking_status=<0": 0.7, "checking_status=0<=X<200": 0.3}, BAD,
        "checking: overdrawn <0 (+0.7) or small 0-200 (+0.3) -> bad")
# --- credit history ---
onehots(2, {"credit_history=critical/other existing credit": 0.7}, GOOD,
        "history: critical/other existing credits (established borrower) -> good")
onehots(3, {"credit_history=delayed previously": 0.5, "credit_history=no credits/all paid": 0.6,
            "credit_history=all paid": 0.8}, BAD,
        "history: delayed / no credits / all paid at this bank -> bad")
# --- purpose ---
onehots(4, {"purpose=used car": 0.7, "purpose=radio/tv": 0.3, "purpose=retraining": 0.5,
            "purpose=domestic appliance": 0.2}, GOOD,
        "purpose: used car / radio-tv / retraining -> good")
onehots(5, {"purpose=new car": 0.3, "purpose=education": 0.3, "purpose=repairs": 0.2,
            "purpose=furniture/equipment": 0.2}, BAD,
        "purpose: new car / education / repairs / furniture -> bad")
# --- savings ---
onehots(6, {"savings_status=>=1000": 0.7, "savings_status=500<=X<1000": 0.5,
            "savings_status=no known savings": 0.3, "savings_status=100<=X<500": 0.1}, GOOD,
        "savings: substantial or unknown savings -> good")
onehots(7, {"savings_status=<100": 0.25}, BAD, "savings: under 100 DM -> bad")
# --- numeric hinges (risk grows with size/length of commitment, youth) ---
lib.hinge(net, 0, 8, "duration", 12, scale=lib.per_raw("duration", 0.03))
readout[8] = BAD; net.describe(0, 8, "duration above 12 months, +0.03 bad per month")
lib.hinge(net, 0, 9, "credit_amount", 4000, scale=lib.per_raw("credit_amount", 0.0001))
readout[9] = BAD; net.describe(0, 9, "credit amount above 4000 DM, +0.1 bad per 1000 DM")
lib.hinge(net, 0, 10, "installment_commitment", 1, scale=lib.per_raw("installment_commitment", 0.2))
readout[10] = BAD; net.describe(0, 10, "instalment rate above 1 (% of income), +0.2 bad per step")
lib.hinge(net, 0, 11, "age", 30, scale=lib.per_raw("age", 0.04), above=False)
readout[11] = BAD; net.describe(0, 11, "age below 30, +0.04 bad per year younger")
# --- stability / collateral ---
onehots(12, {"property_magnitude=real estate": 0.2, "housing=own": 0.2, "other_parties=guarantor": 0.6,
             "foreign_worker=no": 0.6, "employment=4<=X<7": 0.3, "employment=>=7": 0.1,
             "personal_status=male single": 0.2, "own_telephone=yes": 0.1}, GOOD,
        "stability: real estate, own home, guarantor, non-foreign worker, steady job -> good")
onehots(13, {"property_magnitude=no known property": 0.4, "other_payment_plans=bank": 0.4,
             "housing=for free": 0.2, "employment=<1": 0.2, "employment=unemployed": 0.2,
             "personal_status=female div/dep/mar": 0.1}, BAD,
        "instability: no property, other bank instalments, free housing, new/no job -> bad")

for u, cls in readout.items():
    net.W[1][cls, u] = 1.0
# prior: ~69% good, plus offset for the always-on average bad evidence (instalment, duration, youth)
net.b[1][GOOD] = 1.2
net.b[1][BAD] = 0.0
net.save()
