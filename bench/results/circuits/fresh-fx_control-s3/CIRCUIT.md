# Circuit: next-day EUR direction (6 -> 8 relu -> 2)

The model adds four clipped ramps (0 to 1) to a bias. Each ramp is a relu pair: one unit starts it, the other clips it.
The score is logit(up) - logit(down); above 0 means "up".

- **Bias, -0.7:** with no signal active, lean down.
- **u0/u1, one-day reversal, +1.2:** starts when today's return is below -0.10%, full at -0.20%. A fall tends to bounce.
- **u2/u3, late week, +1.2:** off Monday to Wednesday, full on Thursday and Friday.
- **u4/u5, 20-day uptrend, +1.0:** starts at +0.2%, full at +0.7%. Mild momentum.
- **u6/u7, 5-day spike, -2.2:** starts at +0.6%, full at +1.6%. An overextended move cancels the momentum signal.

Volatility and the emerging-market flag are not used.

**Result:** try 1 of 10, accuracy 0.844 (27/32), log loss 0.485, majority baseline 0.531. This is in-sample.
**Caveats:** rules and thresholds were chosen after looking at the same 32 rows, so expect much lower accuracy on new data;
daily FX direction is close to a coin flip. The weakest rules are late week (7 rows, 6 up) and the 5-day spike (2 rows, both
down). The late-week rule has no strong economic reason behind it. The five misses were left alone to avoid memorising rows.
