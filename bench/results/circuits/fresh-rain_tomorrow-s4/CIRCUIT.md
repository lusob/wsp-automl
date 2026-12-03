# Rain-tomorrow circuit (13 -> 7 relu -> 2)

One hand-set rain score D = logit(rain) − logit(dry); the output is dry = −D/2, rain = +D/2.

Hidden units (layer 1):
- u0 hours of rain today, ramp from 0; u1 hours above 12, subtracted to cap it.
  Together: +0.25 per rain hour up to 12 h (wet spells persist; strongest signal).
- u2/u3 cloud cover pass-through pair: +0.03 per % above the mean, but only half that slope below
  the mean (a clear sky is only mildly reassuring).
- u4/u5 humidity pass-through pair: +0.04 per % above the mean, half slope below the mean.
- u6 pressure above 1015 hPa: −0.15 per hPa (anticyclone → fair weather, overrides drizzle under a high).

Read-out: D = −1.5 + the terms above (the bias carries the dry prior). A typical rainy day today
(7+ h, cloudy, humid) gives D ≈ +2…+4. A dry clear day gives D ≈ −2…−3.

Result (in-sample, 32 rows): accuracy 0.8125 (trivial 0.5625), log loss 0.549.
Errors: 5 of the 6 are "rain tomorrow" after a dry, clear day today (e.g. a front arriving from outside). Today's
local weather can't see those coming. The 6th is a heavy-rain day in New York followed by clearing (rising pressure, strong wind).
Latitude, month, temperatures, dew point, wind, radiation and pressure change are unused, on purpose.
