# Circuit: gust persistence with saturation + weak season term

Network: 14 -> 3 (relu) -> 2. Logit[calm] = 0; logit[windy] carries all the evidence.

Hidden units (layer 1):
- **u0**: today's max gust above 25 km/h, +1 per 10 km/h. Persistence: weather regimes last more than a day,
  so gusty days tend to be followed by gusty days.
- **u1**: same ramp above 50 km/h, subtracted from u0 in the read-out. The gust evidence is therefore
  flat beyond 50 km/h: extreme gusts usually come from a passing storm or front that is gone by tomorrow,
  so they shouldn't make the model more confident (the 94 and 73 km/h training days were followed by calm days).
- **u2**: months since June, +1 per month. Weak autumn term (storm season builds through Jul to Nov).

Read-out: logit[windy] = 1.2·(u0 − u1) + 0.2·u2 − 2.4.
- The decision boundary is a gust today of ~40 km/h (matching the target threshold) in September,
  shifting by about 1.7 km/h per month (lower later in autumn).
- Logit range is about −2.2 (calm, light-gust July day) to +1.6 (gusts ≥ 50 km/h in November), so probabilities stay moderate.

Results (in-sample, 32 rows): accuracy 0.75 (baseline 0.69), log loss 0.53.
Remaining errors are gusty days that calmed down. They don't share a common pattern in pressure,
humidity, latitude or wind direction, so I added no extra rules to avoid memorising single rows.
