# Circuit: "f4 high AND f1 not low" → c1

Network: 12 → 4 (relu) → 2. Only f4 and f1 are used; all other weights are zero.

**Layer 1: two bounded step detectors, each made from a pair of relu hinges (step = relu(a) − relu(a−1))**
- u0, u1: **f4 step** (A). Goes from 0 to 1 as f4 rises from 15.6 to 16.3. That is the gap in the data: every c1 row has
  f4 ≥ 16.3, and 13 of the 15 c0 rows have f4 ≤ 15.6. f4 is the main separator (class means 11.8 vs 17.9).
- u2, u3: **f1 step** (B). Goes from 0 to 1 as f1 rises from 43.5 to 43.65. Low f1 (< 43.6) appears only in c0 rows
  (4 of 4). This step overrules the two c0 rows that have high f4 (f1 = 42.24 and 43.56).

**Read-out (soft AND)**: logit(c1) − logit(c0) = 5·A + 5·B − 7.5
- both conditions true → +2.5 (c1, p ≈ 0.92)
- only one true → −2.5 (c0, p ≈ 0.92)
- neither true → −7.5 (confident c0)

Result (in-sample, try 1): 32/32 correct, log loss 0.088. The least confident row is the c0 row with f1 = 43.56, which
sits inside the f1 ramp (p = 0.60). The f4 rule alone gets 30/32. The f1 rule rests on only 4 rows and has a tight margin
(43.56 vs the lowest c1 value of 43.65), so it is the part most likely to fail on new data.
