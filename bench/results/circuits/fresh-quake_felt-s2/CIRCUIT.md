# Circuit: was the earthquake felt? (8 -> 64 -> 32 -> 2, relu; 25 layer-2 units used)

The network adds up log-odds of `felt`, split evenly between the two logits.
- **Layer 1**: 64 ramps in raw units (degrees past a region edge, km of depth, magnitude above a threshold).
- **Layer 2, regions**: 18 lat/lon boxes, `relu(1 - degrees outside)`: 1 inside, fading to 0 one degree outside.
- **Layer 2, pass-throughs**: 7 single ramps (magnitude x2, depth, station distance, gap, station count, far south).

**Baseline**: a shallow M4.5 in an average foreign location has log-odds -1.6 (about 17% felt).
- **Magnitude**: +1.5 per unit, +1.0 more per unit above M5.
- **US reporting**: contiguous US and Texas/Gulf +5.05, Hawaii +4.05, Puerto Rico +2.55, Alaska +1.5
  (Anchorage area +1.8 more), West Texas oil field -2.0. Small US events count because DYFI is widely used there.
- **Populated regions abroad**: Mediterranean +1.9, New Zealand +1.5, Andes +1.4, Iran-Sichuan +1.3, Japan +1.0,
  Philippines/Taiwan +0.8, Central America +0.5, western Indonesia +0.4.
- **Empty ocean**: Tonga -1.0, Fiji -1.0, mid-Atlantic -1.2, -0.15 per degree south of 43S.
- **Depth / remoteness**: -0.004 per km below 40 km, -0.12 per degree of station distance over 3, -0.006 per degree of
  gap over 150; +0.006 per station over 80. UTC hour is unused.

**Result**: 1 try, 31/32 in-sample (majority baseline 28/32); log loss 0.237. The miss (M5.6, Flores) is left alone on purpose.
**Caveat**: weights are domain estimates set after reading all 32 rows; the Asia offset was nudged 1.1 -> 1.3 so the
Sichuan row lands on `felt`. The score is therefore optimistic, and most regions have few or no training rows.
