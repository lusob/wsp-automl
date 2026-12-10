# Ozone > 100 ug/m3 tomorrow: persistence + weather adjustment

One hidden layer, 10 relu units in raw units. They sum to a score s = log-odds of `high`; logits = (+s/2, -s/2).

- **u0, u1 persistence (main driver):** +0.075 per ug/m3 of today's ozone above 40, neutral at 100; only +0.015 above 150.
- **u2 warmth:** +0.10 per C of tomorrow's max temperature above 10 C (neutral at 25 C).
- **u3 sunshine:** +0.15 per MJ/m2 of solar radiation above 4 (neutral at 16).
- **u4, u5 change of air mass:** +/-0.15 per C of warming/cooling from today to tomorrow.
- **u6 dispersion:** -0.12 per km/h of max wind above 10 (neutral at 13); calmer than 10 gives no extra credit.
- **u7 cloud:** -0.0075 per % (neutral at 50%). **u8 humidity:** -0.015 per % above 40 (neutral at 70%).
- **u9 NOx titration:** -0.015 per ug/m3 of NO2 above 30.
- **Bias:** -0.3 towards `ok`. Latitude and month are unused (their effect comes through temperature and sun).

In short: "today's ozone, shifted up by hot, sunny, calm weather and down by cool, cloudy, windy weather, against 100".

**How it was set:** slopes are domain priors, not fitted. Before the first try I worked a draft score by hand on about a
dozen training rows; the wind floor at 10 and the NO2 unit were added after one row (ozone 82, wind 4.5, NO2 48) came out wrong.
**Result:** 1 try used; 32/32 correct, log loss 0.092. This is in-sample, so expect lower accuracy on new data.
