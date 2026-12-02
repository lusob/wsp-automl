# Circuit: hand-set credit-risk scorecard (54 → 11 relu → 2)

The model works like a bank scorecard. Each of the 11 hidden relu units checks for one risk or protective factor. The `bad` logit adds up those units with hand-picked weights, and the `good` logit is fixed at 0.

Hidden units (with their weight in the `bad` logit):
- u0 checking account weak (1.2 if <0 DM, 1.0 if 0–200 DM): **+1.6**. This is the strongest single risk signal.
- u1 no checking account or ≥200 DM: **−1.0** (protective).
- u2 duration ramp: 0 up to 18 months, then +1 for each extra 12 months: **+1.2**.
- u3 credit amount ramp: 0 up to 4000 DM, then +1 for each extra 3000 DM: **+0.8**.
- u4 savings below 500 DM: **+0.5**.
- u5 property risk (1 if no known property, 0.5 for car or life insurance, 0 for real estate): **+1.0**.
- u6 credit history "critical/other existing credits", meaning an established borrower: **−0.8**.
- u7 risky history (1 if delayed previously, 0.6 if no credits or all paid): **+0.8**.
- u8 risky purpose (new car or business 1, education 0.5): **+1.0**.
- u9 housing "for free": **+1.0**.
- u10 a guarantor backs the loan: **−1.2** (protective).

Read-out: `logit_bad = Σ w·u − 3.4` and `logit_good = 0`. The −3.4 bias means about three solid risk factors are needed before the model predicts `bad`. For example, a weak checking account plus a long loan plus a risky purpose or no collateral is enough. A missing checking account (or ≥200 DM), real-estate collateral and a short loan push the score well below the threshold. The logits mostly range from about −5 to +5, so the probabilities stay reasonable.

Result (in-sample, try 2): accuracy 1.00, log loss 0.14. Try 1 had no guarantor unit and scored 31/32. I added u10 because a guarantor is a standard risk reducer in credit scoring, but in this data only one row has one.
