# Circuit: additive c0-evidence score (54 → 8 relu → 2)

The model is a hand-set point score. logit_c1 = 0; logit_c0 = −1.2 (prior favouring the 69% majority c1) + evidence.

Layer-1 detectors (all relu; one-hot units are 0/1 indicators):
- u0 `f2 ∈ {L0, L1}`: the c0-heavy levels of f2 (80% / 56% c0) → **+1.5**
- u1 `f6 = L2`: every train row with f6=L2 is c1 → **−2.0**
- u2 `f14 ∈ {L7, L0}`: 75–80% c0 → **+1.5**
- u3 `f14 = L1`: 91% c1 → **−1.0**
- u4−u5: a clipped step "f11 > 4.6" (two steep hinges subtracted, output in [0,1]); c0 rows have much higher f11 (mean 7.5 vs 3.5) → **+1.0**
- u6−u7: a clipped step "f12 > 19.7" (same construction); c0 mean 20.7 vs 18.5 → **+1.0**

Decision: predict c0 when the score is > 0. In practice that takes two or more c0 signals (for example, f2 L0/L1 together with
f14 L7/L0 or high f11/f12) and no f6=L2. Logit differences fall between about −4 and +4.

Result on the training data (in-sample): 31/32 correct, log loss 0.197. The one miss is a c1 row that has f2=L0 and both high
f11 and high f12, which f6=L2 only partly offsets. I left it alone on purpose because fixing it would mean fitting one row.
