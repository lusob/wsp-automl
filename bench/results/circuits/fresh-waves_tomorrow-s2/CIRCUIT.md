# Circuit: a small wave forecast (11 -> 3 relu -> 2)

The network estimates tomorrow's maximum wave height in metres and compares it with 2.5 m.

- **u0, persisting sea:** 0.5 + 0.55 * wave height + 0.20 * swell height + 0.03 * (period - 9.2 s)
  - 0.005 * (today's wind - 28 km/h). Swell counts extra because it decays slowly; wind sea needs continued wind.
- **u1, wind growth:** 0.02 m per km/h of tomorrow's max wind above 22 km/h.
- **u2, strong-wind growth:** another 0.02 m per km/h above 30 km/h (growth is convex in wind speed).
- **Read-out:** log-odds(rough) = 3.5 * (u0 + u1 + u2 - 2.5), split evenly between the two logits.
  The slope 3.5 is a judgement that the height estimate is off by roughly 0.5 m.

Unused inputs: latitude, month, wind-wave height, 24 h wave change, gusts (r = 0.96 with wind), pressure change.

How the weights were set: the form comes from wave physics. The coefficients were chosen by judgement and adjusted
by mental arithmetic against the labelled training rows before the first try, so the score is in-sample and optimistic.
Result (1 try used): accuracy 30/32 = 0.9375, log loss 0.318, majority baseline 0.6875.
Known misses, left alone on purpose: a 3.04 m sea that fell below 2.5 m with 38 km/h wind forecast, and a 1.96 m sea
that rose to 2.5 m with only 23 km/h wind. Several other rows sit close to the 2.5 m boundary (p about 0.53).
