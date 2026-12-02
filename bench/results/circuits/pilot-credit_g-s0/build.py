"""build.py — hand-written credit-risk circuit (see BRIEF.md and lib.py).

Layer 1 = interpretable risk detectors (relu, mostly 0/1 or ramps).
Read-out: logit_bad = sum of hand-set risk weights * detectors + bias; logit_good = 0.
"""
import numpy as np
import lib

F = lib.feat
net = lib.Net([11], act="relu")
W, b = net.W[0], net.b[0]

# u0: weak/negative checking account (classic strongest risk signal)
W[0, F("checking_status=<0")] = 1.2
W[0, F("checking_status=0<=X<200")] = 1.0
net.describe(0, 0, "checking account weak: 1.2 if <0, 1.0 if 0..200 DM, else 0")

# u1: no checking account or >=200 DM (good sign)
W[1, F("checking_status=no checking")] = 1.0
W[1, F("checking_status=>=200")] = 1.0
net.describe(0, 1, "checking account absent or >=200 DM (protective)")

# u2: long loan duration ramp, +1 per 12 months above 18 months
lib.hinge(net, 0, 2, "duration", 18, scale=lib.per_raw("duration", 1 / 12))
net.describe(0, 2, "duration above 18 months, +1 per extra year")

# u3: large credit amount ramp, +1 per 3000 DM above 4000
lib.hinge(net, 0, 3, "credit_amount", 4000, scale=lib.per_raw("credit_amount", 1 / 3000))
net.describe(0, 3, "credit amount above 4000 DM, +1 per extra 3000 DM")

# u4: weak savings
W[4, F("savings_status=<100")] = 1.0
W[4, F("savings_status=100<=X<500")] = 1.0
net.describe(0, 4, "savings below 500 DM")

# u5: property risk (no collateral)
W[5, F("property_magnitude=no known property")] = 1.0
W[5, F("property_magnitude=car")] = 0.5
W[5, F("property_magnitude=life insurance")] = 0.5
net.describe(0, 5, "property risk: 1 no known property, 0.5 car/life insurance, 0 real estate")

# u6: credit history 'critical/other existing credits' (in this dataset a good sign: established borrower)
W[6, F("credit_history=critical/other existing credit")] = 1.0
net.describe(0, 6, "credit history critical/other existing credits (protective)")

# u7: risky credit history
W[7, F("credit_history=delayed previously")] = 1.0
W[7, F("credit_history=no credits/all paid")] = 0.6
W[7, F("credit_history=all paid")] = 0.6
net.describe(0, 7, "risky credit history: 1 delayed previously, 0.6 no credits / all paid at this bank")

# u8: risky purpose
W[8, F("purpose=new car")] = 1.0
W[8, F("purpose=business")] = 1.0
W[8, F("purpose=education")] = 0.5
net.describe(0, 8, "risky purpose: new car / business (1), education (0.5)")

# u9: housing for free (no own home, no rent record)
W[9, F("housing=for free")] = 1.0
net.describe(0, 9, "housing for free")

# u10: a guarantor backs the loan (protective)
W[10, F("other_parties=guarantor")] = 1.0
net.describe(0, 10, "loan backed by a guarantor (protective)")

# read-out: logit_bad = risk score, logit_good = 0
risk_w = np.array([1.6, -1.0, 1.2, 0.8, 0.5, 1.0, -0.8, 0.8, 1.0, 1.0, -1.2])
net.W[1][0, :] = risk_w
net.b[1][0] = -3.4
net.W[1][1, :] = 0.0
net.b[1][1] = 0.0

net.save()
