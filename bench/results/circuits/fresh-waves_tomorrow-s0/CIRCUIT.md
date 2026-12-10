# Circuit: hand-written wave forecast (11 -> 4 -> 4 -> 2, relu)

The network estimates tomorrow's maximum wave height in metres and calls the sea `rough` if the estimate exceeds 2.4.

**Layer 1: ingredients (raw units)**
- u0: today's max wave height. u1: today's max swell height.
- u2: tomorrow's max wind above 25 km/h. u3: tomorrow's max wind above 42 km/h.

**Estimate** = 0.35 + 0.35*wave + 0.40*swell + 0.03*u2 + 0.04*u3
- Swell counts through both wave and swell, so it persists more than today's wind sea, which dies if the wind drops.
- The second wind hinge makes wind-sea growth faster than linear, so a gale can make a modest sea rough.

**Layer 2: margin from the 2.4 m cut**
- u0/u2: metres above / below the cut. u1/u3: the part of that margin beyond 0.8 m.

**Read-out**: logit difference of 5 per metre near the cut, 1 per metre beyond 0.8 m, to limit over-confidence.

**Not used**: latitude, month, period, 24 h wave change, today's wind, wind-wave height, gusts, pressure change.
**Caveat**: coefficients come from domain judgement, checked by hand against the 32 training rows; the cut sits in the gap
between classes there. The 100% accuracy (try 1) is in-sample, so expect errors on new rows close to the cut.
