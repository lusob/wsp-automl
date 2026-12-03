# Circuit: persistence + dispersion (12 -> 2 relu -> 2)

**Idea.** Daily PM2.5 is strongly persistent: in the training data, every city-day above 15 ug/m3 stays `high` tomorrow.
Tomorrow's wind adjusts this, because calm air lets particles build up and windy air spreads them out.

**Score** (raw units): `s = pm25_today + 0.5 * (15 - wind_max_tomorrow_kmh)`, an "effective PM2.5".
Each km/h of wind below 15 adds 0.5 ug/m3 and each km/h above takes 0.5 away. The logit is `0.6 * (s - 15)`,
so the boundary is at the WHO 15 ug/m3 guideline itself.

**Hidden units** (both use the same linear score; only their biases differ):
- u0 = relu(score + 3), the risk score floored at -3.
- u1 = relu(score - 3), the part of the score above +3.

**Read-out.** high logit = u0 - u1 - 3 = clip(score, -3, 3); ok logit = 0. Clipping keeps very polluted days
(90+ ug/m3) and very clean days at about 95% confidence instead of growing without limit, which helps log loss.

**Result (in-sample).** 31/32 correct (acc 0.969, log loss 0.135). The miss is a 11.65 ug/m3 day with moderate
wind that rose above 15. Fixing it would need a single-row rule (humidity or ozone), so I chose not to.
