# Circuit: a hand-written wave forecast (11 -> 8 relu -> 2), try 2

The network estimates tomorrow's max wave height minus 2.5 m, then multiplies by 3.5 to get the
logit difference (rough - moderate). Contributions to the forecast, in metres:

- **u0 / u1, persistence**: 0.8 x (today's max wave - 2.4 m). This is the dominant term.
- **u2 / u3, wind tomorrow** (average of wind and gusts/1.36): +0.25 per 10 km/h above 32, -0.15 per 10 km/h below.
- **u4, strong wind**: a further +0.20 per 10 km/h above 42, because wave growth is superlinear.
- **u5, wind dropping**: -0.25 per 10 km/h of fall from today to tomorrow, beyond the first 5 km/h.
- **u6, falling sea**: -0.15 per metre of 24 h wave-height decrease beyond 0.2 m.
- **u7, falling pressure**: +0.05 per 10 hPa of fall beyond 3 hPa (nearly negligible).

Not used: latitude, month, period, and the swell / wind-wave split.

Coefficients come from physical judgement, not fitting. After try 1, u5 was strengthened (-0.10 to -0.25)
and u7 halved (0.10 to 0.05) in response to two missed rows where a storm had already peaked; both are still missed.

In-sample result: accuracy 27/32 = 0.844 (majority 0.688), log loss 0.492. There is no held-out estimate.
Misses: one sudden jump from 1.32 m, two ~3 m seas that died overnight, two storms past their peak.
They were left alone rather than adding row-specific rules.
