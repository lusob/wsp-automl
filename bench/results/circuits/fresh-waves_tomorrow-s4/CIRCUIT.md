# Circuit: forecast tomorrow's wave height in metres, compare with 2.5 m

**Layer 0 (physical quantities, raw units) and their contribution to the forecast H**
- u0 today's max wave: +0.68 m per m (persistence, with mean reversion in the bias)
- u1 tomorrow's wind: +0.02 m per km/h; u2 above 32 km/h: +0.04 more; u3 above 42 km/h: +0.04 more (convex wind-sea growth)
- u4 pressure fall: +0.02 m per hPa (low approaching); u5 pressure rise: -0.03 m per hPa (storm passed)
- u6 wind easing by more than 5 km/h from today to tomorrow: -0.02 m per km/h (wind sea decays)
- u7 absolute latitude: +0.009 m per degree (storm-track exposure); u8 tomorrow's gusts: +0.005 m per km/h

**Layer 1**: u0 = metres above 2.5, u1 = metres below 2.5, u2 = metres above 3.6 (flattens confidence).

**Read-out**: `rough` minus `moderate` logit = 3.6 per metre from 2.5 m, reduced to 0.72 per metre above 3.6 m.

Not used: month (hemispheres are mixed), swell and wind-wave height (largely contained in wave height), period, 24 h wave change.

**Provenance**: coefficients were set by hand from domain knowledge after viewing all 32 training rows. After try 1
(29/32), latitude (0.006 to 0.009) and pressure rise (-0.02 to -0.03) were nudged to flip two borderline rows.
Try 2 scores 31/32 in-sample, so that figure is optimistic; those two rows sit at p = 0.52 and 0.53.
Known miss: wave 1.54 m, wind 38.8 km/h, rough. A similar row (1.88 m, 38.4 km/h) is moderate, so it was left alone.
