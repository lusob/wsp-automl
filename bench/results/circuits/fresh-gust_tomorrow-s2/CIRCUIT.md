# Circuit: tomorrow's strong gusts (≥40 km/h)

One relu layer, 6 units, all measured in raw units (km/h or hPa). Read-out: logit(windy) − logit(calm) = sum of units × weight.

**Core idea — persistence:** windy weather regimes last more than a day, so today's max gust is the main evidence.
- u0 = km/h of gust above 35.1 (weight +0.3), u1 = km/h of gust below 35.1 (weight −0.3): one signed ramp that crosses zero at 35 km/h.
- u2 = km/h below 25 (weight +0.3): flattens the calm side so very calm days don't get extreme logits (floor ≈ −3).
- u5 = km/h above 45 (weight −0.3): flattens the windy side (ceiling ≈ +3).

**Synoptic modifiers:**
- u3 = hPa of sea-level pressure below 1004 (weight +0.5): a deep low or tropical cyclone means more wind is coming, even if today's gusts are moderate.
- u4 = hPa of 24 h pressure rise beyond +3 (weight −0.6): a high building in behind a front means the wind is easing, even after a gusty day.

Result (in-sample, 32 rows): accuracy 0.9375, log loss 0.337. Majority baseline: 0.6875.
Known misses: two rainy, overcast days at 23.55° latitude where the gusts came with showers and didn't persist.
I didn't add a rule for them because it would only fit those two rows.
