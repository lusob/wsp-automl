"""build.py — write the network by hand here (see BRIEF.md and lib.py)."""
import numpy as np
import lib

net = lib.Net([6], act="relu")
F = lib.feat

# ---- Unit 0/1: hand-written categorical risk score (positive = riskier), passed as relu pair ----
risk = {
    # checking account: the classic strongest signal
    "checking_status=<0": 1.0, "checking_status=0<=X<200": 0.5,
    "checking_status=no checking": -0.9, "checking_status=>=200": -0.9,
    # history: "critical/other existing credit" is famously associated with good payers
    "credit_history=critical/other existing credit": -0.8,
    "credit_history=all paid": -0.2, "credit_history=delayed previously": -0.2,
    # savings
    "savings_status=<100": 0.3, "savings_status=100<=X<500": 0.4,
    "savings_status=500<=X<1000": -0.4, "savings_status=no known savings": -0.3,
    "savings_status=>=1000": -0.6,
    # employment stability
    "employment=<1": 0.4, "employment=unemployed": 0.3, "employment=4<=X<7": -0.6,
    "employment=>=7": -0.1,
    # purpose
    "purpose=business": -0.6, "purpose=radio/tv": -0.3, "purpose=furniture/equipment": 0.4,
    "purpose=used car": 0.3, "purpose=repairs": 0.2,
    # personal status
    "personal_status=female div/dep/mar": 0.5, "personal_status=male mar/wid": -0.6,
    "personal_status=male single": -0.2,
    # collateral / housing
    "property_magnitude=no known property": 1.0, "property_magnitude=car": -0.2,
    "housing=rent": 0.7, "housing=for free": 0.7,
    # other instalment plans at stores
    "other_payment_plans=stores": 0.5, "other_payment_plans=bank": -0.2,
    # job
    "job=unskilled resident": 0.4,
    "foreign_worker=no": -0.3, "other_parties=guarantor": -0.4,
}
for name, w in risk.items():
    net.W[0][0, F(name)] = w
    net.W[0][1, F(name)] = -w
net.describe(0, 0, "relu(+risk score): categorical evidence of bad credit (checking, history, savings, job, housing...)")
net.describe(0, 1, "relu(-risk score): categorical evidence of good credit")

# ---- Numeric hinges ----
lib.hinge(net, 0, 2, "duration", 24, scale=1.0)        # per std (~11 months) above 2 years
net.describe(0, 2, "duration above 24 months (ramp, per ~11 months)")
lib.hinge(net, 0, 3, "credit_amount", 7000, scale=1.0)  # per std (~3400 DM) above 7000
net.describe(0, 3, "credit amount above 7000 (ramp, per ~3400)")
lib.hinge(net, 0, 4, "age", 27, scale=1.0, above=False)  # per std (~13 y) below 27
net.describe(0, 4, "age below 27 (ramp, per ~13 years younger)")
lib.hinge(net, 0, 5, "age", 45, scale=1.0, above=True)
net.describe(0, 5, "age above 45 (ramp): mature applicants are safer")

# ---- Read-out: logit_bad - logit_good = risk ----
contrib = np.array([1.0, -1.0, 0.8, 0.5, 1.5, -0.5])   # each unit's push toward 'bad'
prior_good = np.log(22 / 10)                             # ~0.79
net.W[1][0] = 0.65 * contrib
net.W[1][1] = -0.65 * contrib
net.b[1] = np.array([-0.5 * prior_good, 0.5 * prior_good])
net.save()
