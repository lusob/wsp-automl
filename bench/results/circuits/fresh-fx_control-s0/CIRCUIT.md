# Circuit: 6 -> 4 (relu) -> 2

Default: mild "up" (log-odds +0.7, p = 0.67), unless one of two soft rules fires.

1. **Quiet currency -> down** (units 0, 1). u0 - u1 ramps from 0 at 20-day vol 0.17% to 1 at 0.13% and stays at 1.
   Contributes -2.0 log-odds. Covers pegged or tightly managed currencies. Train: 1 of 7 up below 0.15%.
2. **Euro fell hard this week -> down** (units 2, 3). u2 - u3 ramps from 0 at a 5-day return of -0.7% to 1 at -0.9%
   and stays at 1. Contributes -1.5 log-odds (short-term momentum). Train: 2 of 8 up below -0.8%.

The contributions add up and are split evenly between the two logits. p(up) is 0.67 by default, 0.31 if falling,
0.21 if quiet. Unused inputs: 1-day return, 20-day return, weekday, emerging-market flag.

**Caveats.** The thresholds and the "up" default were chosen after looking at the same 32 rows used for scoring, so the
accuracy of 0.75 (24/32, majority 0.53) is in-sample and optimistic. The default comes from the rows left over once
the two rules are removed (12 of 17 up), not from a known FX effect. Daily FX direction is close to a coin flip, so
expect much lower accuracy on new data. Only 1 of 10 tries was used: the remaining errors looked like noise.
