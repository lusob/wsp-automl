# Circuit: estimate tomorrow's wave height, compare with 2.5 m

Network 11 -> 7 -> 3 -> 2, relu. Every weight is a hand-chosen round number; nothing was fitted.

**Layer 1, ingredients (raw units)**
- u0 persisting sea: 0.25 + 0.65 wave + 0.10 swell + 0.04 (period - 9.5) metres.
- u1, u2 tomorrow's wind above 25 and above 45 km/h: wind-sea growth, steeper in strong wind.
- u3, u4 today's wind above / below 30 km/h: wind-driven seas die down, swell persists.
- u5, u6 rising / falling pressure: storm leaving / approaching.

**Layer 2, estimated height H**
H = u0 + 0.03 u1 + 0.02 u2 - 0.01 u3 + 0.01 u4 - 0.02 u5 + 0.02 u6
- u0 = metres above 2.5, u1 = metres below 2.5, u2 = metres above 3.5 (flattens the evidence).

**Read-out**: logit(rough) - logit(moderate) = 3.5 per metre from 2.5 m, about 1 per metre above 3.5 m.

**Not used**: latitude, month, gusts (duplicates wind), wind-wave height, 24 h wave change.

**Result**: 29/32 in-sample (try 1 of 10), log loss 0.279; majority baseline 22/32. The coefficients were chosen after
reading these same rows, so this is not a held-out estimate. Misses: two borderline rows and one 1.7 m sea that turned
rough in light wind. They were left alone rather than tuned to individually.
