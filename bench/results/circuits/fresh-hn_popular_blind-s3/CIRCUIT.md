# Circuit (12 -> 8 relu -> 2), try 1

The network sums evidence d = logit(c1) - logit(c0), starting at -2.5 (c0 is the default).

- **u4, f7=L3 (+1.0):** every c1 row in train has f7=L3; other levels stay strongly c0.
- **u0 - u1, f7=L3 AND f3 low (+2.3):** a step from 0 at f3=-13.43 to 1 at f3=-13.91, flat below that.
  This is the main rule and the only one that can push the prediction to c1.
- **u2, f2 high (-2.0):** veto at the rare value 53.26 (only one train row among L3, so weak evidence).
- **u3, f5 very high (-2.0 per step):** veto, 0 at -29.93 and 1 at -28.96 (0 of 3 L3 rows are c1).
- **u5/u6, f4 (-0.2 per std):** weak tilt, lower f4 slightly favours c1.
- **u7, f1 at its low value (-0.3):** weak tilt against c1.

f6, f8 and f9 are unused: f8/f9 are constant, f6 differs in only two rows with opposite labels.

In-sample accuracy is 28/32 (majority baseline 25/32). There is no held-out estimate: thresholds and
weights were chosen by looking at these same 32 rows, so expect lower accuracy on new data.
The 4 errors were left alone on purpose: two c1 rows without low f3, and two c0 rows nearly
identical to c1 rows. Fixing them would mean memorising individual rows.
