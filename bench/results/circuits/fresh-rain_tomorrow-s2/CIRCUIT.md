# Rain-tomorrow circuit (13 -> 6 -> 6 -> 2, sigmoid; all weights hand-set)

**Idea:** rain tends to persist. The main signal is "it rained for hours today in humid air". Low pressure, the tropics and later months add risk. A sharp rise in pressure means a front has passed and it will clear.

**Layer 1 (soft step detectors, slopes set in raw units):**
- A: precip_hours_today > ~4.5 h (3 per hour around the threshold)
- B: mean humidity > ~70 %
- C: sea-level pressure < ~1017 hPa (no anticyclone)
- D: 24 h pressure change > +5 hPa (front passed, clearing)
- E: |latitude| < ~15 deg (tropics)
- M: month, an almost linear ramp (later in Jul-Nov means wetter, mostly in the tropics)

**Layer 2:** unit 0 = A AND B (sigmoid(10A + 10B - 15)). Units 1-4 sharpen and pass on B, C, D and E. Unit 5 passes on M gently, so it stays roughly linear.

**Read-out:** the dry logit is 0. The rain logit = 1.2 x (2·[A AND B] + 1·B + 1·C + 0.5·E + 4.5·(M - 0.5) - 4·D - 2.75).
So rain needs persistent humid rain today plus some help from pressure or the tropics, or a humid low-pressure tropical day late in the season.
A pressure jump overrides everything and gives dry.

**Result (try 1, in-sample):** 27/32 = 84.4 % (majority baseline 56.3 %), log loss 0.39.
I left the 5 misses alone because they need row-specific rules: two dry-looking days that rained (one tropical, one at mid-latitude in November with high pressure), and a tropical pair with almost the same features but opposite labels.
The other two: a dry day after a 14.5 mm storm, and a rainy-looking tropical day that stayed dry.
