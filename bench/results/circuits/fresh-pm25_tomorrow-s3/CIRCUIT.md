# Circuit: PM2.5 persistence minus tomorrow's washout

12 → 5 relu → 2 logits. The read-out computes one score d = logit(high) − logit(ok) (split ±d/2 across the two logits).

**Idea.** Daily PM2.5 is strongly persistent: today's level is the best predictor of tomorrow's.
Heavy rain (wet deposition) and strong wind (dispersion) tomorrow can pull it down.

**Layer 1 (each slope is 1 per raw unit):**
- u0 = relu(pm25_today − 5), u1 = relu(pm25_today − 14), u2 = relu(pm25_today − 40): pieces of a saturating
  "persistence" curve.
- u3 = relu(precip_tomorrow − 12 mm): heavy-rain washout.
- u4 = relu(wind_max_tomorrow − 18 km/h): strong-wind ventilation.

**Read-out:** d = 0.4·u0 − 0.25·u1 − 0.15·u2 − 0.15·u3 − 0.10·u4 − 3.6
- The persistence curve is −3.6 at or below 5 µg/m³ (confident "ok") and crosses 0 at 14 µg/m³, just under the
  15 µg/m³ guideline. Above 14 the slope drops to 0.15/µg, and above 40 µg/m³ the curve is flat at about +3.9
  (confident "high").
- Washout subtracts 0.15 per mm of rain above 12 mm and 0.10 per km/h of wind above 18 km/h. This flips a moderately
  polluted day (about 20 µg/m³) to "ok" when the forecast is a downpour with strong wind. It is not enough to clear a
  heavily polluted day.

**Result (in-sample, try 1):** 32/32 correct, log loss 0.18. The only uncertain rows have PM2.5 between 13 and 16 µg/m³
today, where p ≈ 0.5–0.55 shows real uncertainty near the threshold. NO2, ozone, temperature, humidity, latitude and
month are deliberately unused: they mostly add information through their link to PM2.5 itself.
