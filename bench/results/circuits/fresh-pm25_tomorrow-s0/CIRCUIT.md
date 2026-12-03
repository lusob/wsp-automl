# Circuit: PM2.5 persistence + dispersion

One hidden layer of 7 relu units, each a hinge in raw units (1 per ug/m3 or per km/h).
The output is a single score d in favour of `high`: logit_high = d/2, logit_ok = -d/2, with K = 1.2.

  d = K * [ 0.5*(clamp(pm25, 8, 18) - 13) + 0.1*(clamp(pm25, 18, 48) - 18)
            - 0.12*(wind_tomorrow - 15) + 0.02*(no2 - 15) ]

- **u0, u1, u2 (PM2.5 today above 8 / 18 / 48):** together they make a piecewise-linear persistence curve.
  It is steep (0.5 per ug) between 8 and 18, where the 15 ug/m3 boundary sits, flatter from 18 to 48, and flat above 48.
  It crosses zero at 13 ug/m3, the threshold where the data flips: every row at 12.5 or below is ok, and all but one row at 13.6 or above is high.
  Saturation keeps extreme smog days (e.g. 120 ug/m3) from producing huge logits.
- **u3, u4 (tomorrow's max wind above / below 15 km/h):** a linear term made of a relu pair.
  Each km/h of wind subtracts 0.12, because a windy day disperses pollution (ok) and a calm day lets it build up (high).
- **u5, u6 (NO2 above / below 15):** a small linear term (0.02 per ug). High NO2 marks urban/traffic emissions that persist.
  It nudges borderline cases only.
- The bias is the constant from the PM2.5 clamp (-2.5 * K). No extra class-prior term is needed because the classes are balanced.

Result (in-sample): 31/32 correct, log loss 0.15. The one miss is a 15.85 ug/m3 `ok` day in a tropical rainy city.
A nearly identical day there (16.21) was `high`, so I deliberately left that case alone.
