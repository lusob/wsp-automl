# Circuit: 12 -> 6 (relu) -> 2

The decision is mostly a threshold on f10. Two weaker signals, f4 and f8, add confidence near the threshold.
Each pair of relu units forms a clipped ramp r = h[a] - h[b] that runs from 0 to 1 between two raw values.

- u0, u1: **f10 ramp** from 7.7 to 8.3. In training, every row with f10 > 8.1 is c1, and nearly every row below it is c0.
- u2, u3: **f4 ramp** from 14 to 17. High f4 supports c1 (f4 is correlated with f10 and f5).
- u4, u5: **f8 ramp** that rises as f8 falls from -39 to -43. Low f8 supports c1.

Read-out: d = logit(c1) - logit(c0) = 4·r10 + 1·r4 + 1·r8 - 3. The logits are ±d/2.
- When f10 is clearly high, d is between +1 and +3, so the prediction is c1.
- When f10 is low, d is at most -1, even if f4 and f8 both favour c1, so the prediction is c0.
- When f10 is near 8, f4 and f8 decide the class.

Result (in-sample): 29/32 accuracy (90.6%) against a 53% majority baseline, with log loss 0.33.
All c0 rows are correct. The three missed c1 rows have low f10 (4.6, 6.5, 7.8) and sit among c0 rows.
I left them alone on purpose: fitting them would mean memorising single rows.
