# Circuit: ozone-exceedance tomorrow (10 → 10 relu → 2)

Only the `high` logit is computed; `ok` stays at 0. So logit(high) − logit(ok) = persistence + 0.6 × weather + bias.

**Persistence (units 0–1).** Ozone usually carries over from one day to the next.
- u0 = relu((ozone_today − 50)/25), u1 = relu((ozone_today − 175)/25). The read-out u0 − u1 is a ramp that is clipped
  at 50–175 µg/m³, so the 523 µg/m³ outlier doesn't produce an absurd logit. The bias −2 centres it at 100 µg/m³.

**Weather for tomorrow (units 2–9, relu +/− pairs passing linear terms through).** These are standard photochemistry drivers:
- u2/u3 sunny: (solar − 17 MJ/m²)/7
- u4/u5 hot: (Tmax_tomorrow − 24 °C)/8
- u6/u7 calm: −(wind − 14 km/h)/4 (calm air lets ozone build up)
- u8/u9 dry: −(humidity − 70 %)/15 (humid, cloudy air suppresses ozone)
Each pair is read out as +0.6·pos − 0.6·neg. Weather adjusts the persistence signal but does not override it.

**Bias.** −2.0 for the ramp centre and −0.4 for the prior log(13/19).

**Result:** 26/32 in-sample (81%; majority baseline 59%), log loss 0.49. Dropping the weather weight from 1.0 to 0.6
raised accuracy from 78% and removed overconfident mistakes. The remaining errors go against the physics: near-identical
117 µg/m³ clear, hot days have opposite labels, and some exceedances happen under 99% cloud and 90% humidity. I left them alone rather than overfit.
