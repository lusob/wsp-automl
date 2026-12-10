# Circuit: storm-risk score (14 -> 6 relu -> 2)

The model is one forecaster's rule: tomorrow is likely to gust to 40 km/h or more when
**today was already gusty**, **the air is moist** and **pressure is falling**.

Layer 1 (6 relu units) passes three z-scored features through relu pairs, so the
read-out can rebuild each signed value (relu(z) - relu(-z) = z):
- u0 / u1: today's max gust above / below its mean (persistence of windy regimes)
- u2 / u3: mean humidity above / below its mean (fronts, convection, maritime air)
- u4 / u5: 24 h pressure change above / below its mean (falling pressure = approaching low;
  rising pressure after a gale = clearing, calming)

Read-out: calm logit = 0; windy logit = 1.2 * (z_gust + z_humidity - z_pressure_change - 0.5).
The -0.5 offset carries the prior (about 31% windy), so a day needs a clearly above-average
combined score to be called windy. Equal weights avoid tuning to individual rows.

Result (in-sample, try 1): accuracy 0.781 vs 0.688 majority baseline; confusion calm 18/4, windy 3/7.
Remaining errors are mostly irreducible: two near-identical equatorial days have opposite labels,
a gusty day with rising pressure (front passed) turned calm, and one windy day had weak gusts and only high humidity.
