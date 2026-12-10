# Circuit: "warm-up day + falling pressure → cooler tomorrow"

Network: 14 → 4 relu → 2. The `not` logit is fixed at 0; the `cooler` logit is a margin built from 4 hinge units.

Idea: daily max temperature tends to swing back. A day that warmed noticeably (warm air arriving ahead of a front) is
the usual setup for a drop of 2 °C or more the next day. Falling pressure means a front or trough is coming. Rising pressure
means a high is building or the front has already gone through.

Hidden units (layer 1):
- **u0** relu(Δtmax − 1.7 °C): warming beyond +1.7 °C. Adds **+1.5 per °C** to the cooler margin.
- **u1** relu(1.7 °C − Δtmax): how far today's change is below +1.7 °C. Adds **−1.0 per °C**, so a day with no
  warming has little to give back (at an average Δtmax of −0.15 °C, p(cooler) ≈ 14%, close to the base rate).
- **u2** relu(−Δpressure): pressure fall over 24 h. Adds **+0.1 per hPa**.
- **u3** relu(+Δpressure): pressure rise over 24 h. Adds **−0.1 per hPa**.

Read-out: margin = sum of the above with no bias, so a +1.7 °C warm-up with steady pressure gives 50/50.
Predict `cooler` when the margin is above 0. Examples: +4.1 °C with a 6 hPa fall gives a margin of about +4 (cooler);
+2.4 °C with an 11.7 hPa rise gives about −0.1 (not, because the front already passed).

In-sample result: 30/32 correct (93.8%, log loss 0.28). The two errors are near the boundary: a +1.3 °C warm-up
under a deep low (1001 hPa) that did cool, and a +2.4 °C warm-up with steady pressure that did not.
No other features are used. With only 5 cooler rows, adding more terms would mean fitting to single rows.
