# Rain-tomorrow circuit (13 → 5 sigmoid → 2)

Forecaster logic: rain tends to persist when today is wet *and* overcast, and tropical moist air
brings showers on its own. Falling pressure adds risk; a strong anticyclone removes it.

Layer 1 (sigmoid soft steps, each ≈0/1):
- **u0 WET**: precip_hours_today > 2.5 h (persistence of today's rain).
- **u1 CLOUDY**: cloud_cover > 70 %.
- **u2 TROPICAL**: dew_point > 19.5 °C (moist convective air mass).
- **u3 FALLING**: 24 h pressure change < −2 hPa (approaching system).
- **u4 HIGH**: sea-level pressure > 1030 hPa (anticyclone, dry).

Read-out: score = −3 + 2·WET + 2·CLOUDY + 4·TROPICAL + 1.5·FALLING − 2·HIGH;
logit(rain) = +0.375·score, logit(dry) = −0.375·score (so the difference is 0.75·score).
- The −3 bias makes WET **AND** CLOUDY necessary (2+2−3 = +1); either alone stays dry.
- TROPICAL alone clears the bias (+1), which acts as an **OR** with the wet-and-cloudy branch.
- FALLING strengthens a borderline case; HIGH pulls toward dry.

Result (in-sample): 27/32 = 84.4 % accuracy, log loss 0.554 (majority baseline 56 %).
Remaining errors are atypical days: wet, cloudy, falling-pressure days that stayed dry, and clear days followed by rain.
