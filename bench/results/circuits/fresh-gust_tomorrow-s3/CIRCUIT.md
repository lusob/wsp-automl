# Circuit: tomorrow's gust >= 40 km/h (14 -> 8 relu -> 2)

Two hand-set rules, each built as a step from a pair of 1-unit-wide relu ramps (ramp(t) - ramp(t+1) is in [0,1]).

**Rule 1 — latitude band 30-37 deg (units 0-3).**
u0/u1 = ramps above 30/31 deg, u2/u3 = ramps above 37/38 deg; band = u0 - u1 - u2 + u3.
In the data the windy days cluster at the ~34 deg stations (7 windy vs 3 calm). Everywhere else only 3 of 22 days are windy.
This is a location effect (mid-latitude stations that pick up westerly / frontal flow in autumn).

**Rule 2 — frontal passage, |24 h pressure change| > 5 hPa (units 4-7).**
u4/u5 = ramps above +5/+6 hPa, u6/u7 = ramps below -5/-6 hPa; front = (u4 - u5) + (u6 - u7).
A big pressure swing means a front or deep low is passing, so tomorrow is likely windy.

**Read-out.** The calm logit is fixed at 0.
windy logit = -1.85 (log-odds of 3/19 outside the band) + 2.7 * band + 3.0 * front.
- Inside the band: p(windy) is about 0.70.
- Outside the band with no front: about 0.14.
- With a front: windy.

Today's gust, wind and humidity were not used: their class means are nearly identical.

In-sample result: 84.4% accuracy (baseline 68.8%), log loss 0.40.
