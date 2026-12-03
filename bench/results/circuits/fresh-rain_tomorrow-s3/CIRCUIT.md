# Rain-tomorrow circuit (13 -> 5 relu -> 2), hand-set weights

Logit difference: `rain - dry = 0.9*S + 0.6*fall + low`. There is no bias, because the split at S = 0 already reflects the 44% rain prior.

- **u0 / u1: moist-overcast score S, split into a relu pair.** S = z(cloud cover) + z(humidity) + 0.5·z(hours of rain today) − 0.5·z(solar radiation).
  A grey, humid, dim day with rain persisting tends to bring rain tomorrow. u0 = relu(S) feeds the rain logit and u1 = relu(−S) feeds the dry logit,
  so the two together pass S through linearly with slope 0.9 per z-unit.
- **u2: sharp pressure fall.** A ramp of 1 per hPa once the 24 h pressure change drops below −4 hPa, which signals an approaching storm. It adds 0.6 per hPa to rain
  and catches rows that are fairly clear today but have a front arriving (e.g. −7 hPa and −10 hPa falls).
- **u3 − u4: deep low in non-desert air.** V = 2·(1007.5 − MSLP) + (humidity − 50)/10, clipped to [0, 3] by subtracting relu(V − 3).
  Low pressure below about 1007 hPa means unsettled weather. The humidity term keeps hot, very dry desert heat lows (MSLP about 1008 hPa, humidity 17–43%) out.
  This unit adds up to +3 to rain.

Result: 25/32 in-sample (78.1%; majority baseline 56.3%), log loss 0.523.
Remaining errors: five "wet today, dry tomorrow" days (cloudy and humid with rain today, then clearing), plus two rainy days that look clear or dry today.
None of the available features separates these physically, so I left them alone instead of fitting rules to individual rows.
