# Rain-tomorrow circuit (13 → 12 → 9 → 2, relu, hand-set)

The network computes one score S (rain minus dry) and splits it evenly between the two logits: rain = S/2 and dry = −S/2.
**Layer 1 (detectors, slopes in raw units):**
- u0−u1: step "rained ≥ 4 h today" (persistence). u2−u3: step "rained ≥ 12 h today" (a persistent rain system).
- u4: a linear moisture score: +0.08 per % humidity above 70, +0.02 per % cloud above 50, +0.12 per km/h of max wind above 14 (offset +10 so the relu stays linear).
- u5−u6: 24 h pressure tendency, clipped to ±3 hPa.
- u7−u8: step "tropical station" (|lat| < 24).
- u9−u10: step "pressure rising ≥ 2 hPa".
- u11: hPa of sea-level pressure below 1010 (deep low or cyclone nearby).
**Layer 2:** passes those features through cleanly (units 0–5, 8) and adds two AND gates:
- unit 6 = rained ≥ 4 h AND pressure rising ≥ 2 hPa. unit 7 = rained ≥ 12 h AND pressure rising ≥ 2 hPa. Rain followed by rising pressure means the front has passed and it is clearing.
**Read-out (S):** +1.2 for ≥ 4 h of rain, +1.0 more for ≥ 12 h, +1·moisture score, −0.35 per hPa of rising pressure,
−1.5 if tropical (convective showers seldom repeat the next day at the same point), +0.3 per hPa below 1010,
−2.2 / −1.0 for the clearing gates (they cancel the persistence bonus and lean dry), and a bias of −0.2 (prior leans slightly dry).
**In plain words:** rain is likely tomorrow if it rained for a long time today, the air is humid, cloudy and windy,
and pressure is low or falling. Rising pressure after rain means it is clearing, and short tropical showers don't persist.
In-sample result (try 3): 29/32 correct (90.6%), log loss 0.31. The misses are a post-frontal shower on a 7.9 hPa rise under clear skies,
a tropical showery day that dried out, and rain after a dry day with falling pressure.
