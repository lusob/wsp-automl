# Circuit: one additive score for the rare class c0

Network: 8 -> 6 (relu) -> 2. All quantities are in z units.

**score = f1 (capped at +2.5) + f3 - f6 (capped at +3) + 0.5 * f8**; predict c0 when score > 2.7.

- u0, u1: f1 level, and a cancelling unit that stops it growing beyond +2.5. High f1 favours c0.
- u2: f3 level. High f3 favours c0 (all four c0 rows have f3 > 69).
- u3, u4: f6 level, and its cap beyond +3. High f6 counts against c0.
- u5: f8 level at half weight. High f8 favours c0.
- Each lower knot is a floor: f1 < -1, f3 < -2, f6 < -1.5 or f8 < -2.5 adds nothing further.
- Read-out: logit(c0) - logit(c1) = 1.5 * (score - 2.7). The threshold makes c1 the default.
- f2, f4, f5 and f7 are not used.

How it was set: weights are round numbers chosen by reading the 32 training rows; the threshold was
placed by hand between the c0 and c1 scores of those same rows. No fitting procedure. One try used.

Result: 31/32 in-sample (majority baseline 28/32), log loss 0.148. There is no held-out estimate, and
with only 4 c0 rows the weights and threshold are weakly supported. Expect lower accuracy on new data.
Known miss: the c0 row with f1 = 12.3, left alone because fixing it would need a one-row rule.
