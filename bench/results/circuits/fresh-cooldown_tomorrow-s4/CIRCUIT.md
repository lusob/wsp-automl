# Circuit: pre-frontal warm-sector detector (14 -> 8 -> 1 -> 2, relu)

Idea: a sharp drop in tomorrow's max (cold front) is most predictable when today sits in the warm sector ahead of a front.
The tell is that the city warmed today while pressure is falling, and it is outside the tropics.

Layer 1 (4 relu pairs; each pair's difference is a clipped 0→1 step):
- u0−u1 "warmed": today's max-temperature change crosses +0.8 → +1.2 °C.
- u2−u3 "falling": the 24 h pressure change drops past −0.8 → −1.2 hPa.
- u4−u5 "storm already here": the pressure change drops past −4.8 → −5.2 hPa. A very sharp fall with overcast skies
  and heavy rain means the system is passing now, and those days were not followed by a ≥2 °C drop.
- u6−u7 "extratropical": |latitude| crosses 23 → 27°. Fronts don't reach the deep tropics.

Layer 2, unit h0 = relu(warmed + falling − storm + extratropical − 2): an AND gate that is 1 only when all three
positive conditions hold and the storm veto is off.

Read-out: logit(cooler) − logit(not) = log(5/27) + 3·h0. Without the pattern, the model predicts "not" with the base-rate
probability (~0.84). With it, the model predicts "cooler" with p ≈ 0.79.

Result (in-sample): 29/32 = 90.6% accuracy vs. 84.4% for the majority baseline. The rule catches 3 of 5 coolers, with
1 false alarm (a warm, falling-pressure day at 56°N). Two coolers are left on purpose: a tropical day with no signal
and a one-off 45.8 °C heat extreme. Any rule for those would just memorise the rows.
