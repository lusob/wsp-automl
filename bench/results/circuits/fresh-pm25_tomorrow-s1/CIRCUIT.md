# Circuit: PM2.5 persistence + wind nudge (12 -> 4 relu -> 2)

Core idea: daily PM2.5 is strongly persistent, so "tomorrow > 15 ug/m3" is mostly "today > 15".
Tomorrow's forecast wind adjusts it slightly: calm air traps pollution, strong wind disperses it.

Hidden units (layer 1):
- u0 = relu(pm25_today - 10), u1 = relu(pm25_today - 20), both 1 per ug/m3. u0 - u1 is a
  ramp clipped to 0..10 between 10 and 20 ug/m3, centred on the 15 ug/m3 WHO guideline.
- u2 = km/h that tomorrow's max wind is below 12 km/h (stagnation -> more "high").
- u3 = km/h that tomorrow's max wind is above 18 km/h (dispersion -> more "ok").

Read-out: score D = 0.8*(u0 - u1) - 4 + 0.15*u2 - 0.15*u3.
D is -4 at <=10 ug/m3, 0 at 15 ug/m3 and +4 at >=20 ug/m3, give or take about 1 from wind.
Logits are high = D/2 and ok = -D/2, so a clear-cut day has a logit gap of about 4.

Result (in-sample, try 1): accuracy 30/32 = 0.9375, log loss 0.21 (majority baseline 0.53).
Remaining errors: two Bogota days at 14.85 / 14.86 ug/m3 with opposite labels (a coin flip),
and one day at 19.1 ug/m3 that came out "ok". I left both alone instead of fitting single rows.
