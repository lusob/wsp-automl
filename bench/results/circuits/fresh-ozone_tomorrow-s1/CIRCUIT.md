# Ozone exceedance circuit (10 -> 5 relu -> 2)

One hand-set linear risk score S for "high" (logit_high = S, logit_ok = 0), built from raw-unit ramps:

- **u0 / u1 – persistence**: ozone today above 20 minus ozone above 200 = today's ozone clipped to [20, 200].
  Weight +0.05 per ug/m3 (100 ug/m3 is neutral). The clip stops a single extreme reading (568) from blowing up the logits.
- **u2 – heat**: tomorrow's max temperature (ramp from 5 C), +0.4 per C, neutral at 25 C. Hot days drive photochemistry.
- **u3 – stagnation**: 30 − tomorrow's max wind, +0.2 per km/h calmer than 15 km/h. Calm air lets ozone accumulate.
- **u4 – dryness**: 100 − tomorrow's humidity, +1/15 per % drier than 70%. Dry, clear air means more ozone production and less washout.
- **Bias** −17.2 holds the neutral points plus a −0.2 lean toward the majority "ok" class.

In raw units: S = 0.05(O3−100) + 0.4(T−25) − 0.2(wind−15) − (RH−70)/15 − 0.2. Predict "high" when S > 0.
Solar radiation, cloud cover, NO2, latitude and month were left out on purpose. Solar and cloud overlap with temperature
and humidity, and in hand checks solar flipped clear high-latitude July rows the wrong way.

Result (in-sample, try 1): accuracy 0.875 (28/32), log loss 0.375. The remaining misses are two "high" days with
low ozone today, plus a cloudy tropical day and a sunny high-latitude July day that were both "ok".
