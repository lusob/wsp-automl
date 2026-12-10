# Circuit: "typical profile" detector

One hidden layer of 10 sigmoid units. Each is a soft step that turns on when a row departs from the c1 profile.
The c1-vs-c0 margin starts at +0.8 (about 69% c1) and each active unit subtracts a fixed, bounded penalty:

- u0: `f6` > -33.04, penalty 2.0
- u1: `f9` > 16.5, penalty 2.0
- u2: `f2` > 49, penalty 1.0 (one training row)
- u3: `f8` < -44, penalty 1.0 (one training row)
- u4 / u5: `f4` < 4.4, penalty 2.0 / `f4` > 12.4, penalty 1.5
- u6: `f3` < -14.6, penalty 1.5
- u7 / u8: `f5` < -32.4, penalty 1.5 / `f5` > -29.4, penalty 1.8
- u9: `f7` is not L3 (including unseen levels), penalty 2.5

Any one fully active unit is enough to predict c0; several together make it more confident. `f1` is unused.

In-sample result (try 1 of 10): accuracy 0.906 vs 0.781 majority, log loss 0.277; all 7 c1 rows found, 3 c0 rows wrong.
Those 3 errors lie among the c1 rows and were left alone rather than memorised.
Caveat: thresholds were read off the same 32 rows (only 7 c1), so expect lower accuracy on new data.
The `f3`, `f4` and `f5` cut-offs are the least certain part.
