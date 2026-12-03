# Circuit: persistence + dispersion score (12 -> 6 relu -> 2)

Idea: PM2.5 is persistent day to day, so today's PM2.5 is the main evidence. Traffic pollution
(NO2) nudges toward "high", and stronger wind tomorrow (better ventilation) nudges toward "ok".

Layer 1 has three clipped ramps. Each is built from a pair of relu hinges in raw units (1 per ug/m3 or km/h):
- u0 − u1 = clip(PM2.5 today, 2, 30). The cap stops very polluted days from producing extreme logits.
- u2 − u3 = clip(NO2 today, 2, 60).
- u4 − u5 = clip(tomorrow's max wind, 5, 25).

The read-out is one risk score (log-odds of "high"):
  s = 0.25·(PM2.5 − 14) + 0.04·(NO2 − 20) − 0.15·(wind_tomorrow − 14)
So PM2.5 ≈ 14 is the tipping point (just under the WHO limit of 15). About 25 ug/m3 more NO2
or about 7 km/h less wind shifts that tipping point by roughly 4 ug/m3 of PM2.5.
Logits: high = +0.35·s, ok = −0.35·s. The 0.7 temper keeps confidence modest because
weather changes can break persistence.

Result (in-sample, 32 rows): accuracy 0.906 (29/32), log loss 0.388; majority baseline 0.531.
Errors: two "ok" days that had high PM2.5 today (a clean-out the inputs don't explain), and one
borderline "high" day with PM2.5 of 13.4.
